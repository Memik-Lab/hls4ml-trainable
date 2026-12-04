"""QKeras quantizers with a scale in a trainable model (docs/trainable/QUANTIZED-TRAINING.md, section 5).

A QKeras layer gives its kernel quantizer ``alpha='auto_po2'`` when it has none (``quantized_bits(4, 0)``,
``binary()``, ``ternary()``); ``alpha='auto'`` is the same without the power of two. QKeras computes the scale of every
output channel from the current full-precision kernel at each forward pass and takes it as a constant in the backward
pass. hls4ml splits such a layer (``qkeras_factorize_alpha``) in the layer, which keeps the levels, the quantized kernel
divided by the scale, and a zero bias, and an ``ApplyAlpha`` layer that multiplies by the scale of the channel and adds
the bias.

In a trainable model the pass of this plugin does the same and also records what training needs: on the layer, the
settings of the quantizer (``scaled_training``, for a layer that is trained); on the ``ApplyAlpha`` layer, that it belongs
to a scaled layer. The scale is then held in a fixed type that holds every power of two of ``Model.ScaleExponents`` (the
type hls4ml chooses, an exponent type of the width the scales of the initial weights need, would not hold the scales
training produces). The hidden copy of the layer's array holds the full-precision kernel; after each update it computes
the scales and the levels (``autograd/scaled.h``) and writes the scale array. Options of the quantizer that have no rule
are refused when the layer is trained, by name.
"""

import numpy as np

from hls4ml.model.optimizer.passes.qkeras import QKerasFactorizeAlpha
from hls4ml.model.quantizers import QKerasBinaryQuantizer, QKerasQuantizer
from hls4ml.model.types import FixedPrecisionType, RoundingMode, SaturationMode, XnorPrecisionType
from hls4ml.trainable.config import layer_trainable, parse_training_config

SCALED_ALPHAS = ('auto_po2', 'auto')
# the layers of QKeras whose scaled quantizers training knows, and the options of a quantizer its get_config() leaves out
HANDLED = ('qkeras.qlayers.QDense', 'qkeras.qconvolutional.QConv1D', 'qkeras.qconvolutional.QConv2D')
LIVE_OPTIONS = ('scale_axis', 'elements_per_scale', 'min_po2_exponent', 'max_po2_exponent')
KINDS = {'bits': 0, 'binary': 1, 'ternary': 2}
PLAN = 'docs/trainable/QUANTIZED-TRAINING.md'


def quantizer_settings(quantizer):
    """('bits' | 'binary' | 'ternary', the settings of the QKeras quantizer) of a quantizer whose scale is a number or
    ``auto``/``auto_po2``, or None for a quantizer without a scale (alpha ``None`` or 1) or any other quantizer."""
    if isinstance(quantizer, QKerasBinaryQuantizer):
        kind = 'binary'
    elif isinstance(quantizer, QKerasQuantizer):
        kind = {'quantized_bits': 'bits', 'ternary': 'ternary'}.get(quantizer.qkeras_config.get('class_name'))
    else:
        kind = None
    if kind is None:
        return None
    settings = dict(quantizer.qkeras_config['config'])
    if settings.get('alpha') in (None, 1):
        return None
    return kind, settings


class AttachQuantizerOptions:
    """Wraps the handler of a QKeras layer: its result, with the options of the kernel quantizer that QKeras' ``get_config``
    leaves out (``scale_axis``, ``elements_per_scale``, ``min_po2_exponent``, ``max_po2_exponent``) on the dictionary of the
    layer as ``scale_options`` (a name without 'quantizer': upstream's configuration reads every such key as a quantizer).
    hls4ml's conversion does not see the options either; training refuses them by name."""

    def __init__(self, handler):
        self.handler = handler

    def __call__(self, layer, in_tensors, out_tensors):
        result = self.handler(layer, in_tensors, out_tensors)
        quantizer = getattr(layer, 'kernel_quantizer_internal', None)
        options = {key: getattr(quantizer, key, None) for key in LIVE_OPTIONS}
        options = {key: value for key, value in options.items() if value is not None}
        if options:
            configs = [result] if isinstance(result, dict) else list(result)
            for config in configs:
                if isinstance(config, dict) and config.get('name') == layer.name:
                    config['scale_options'] = options
        return result

    def __getattr__(self, name):
        return getattr(self.handler, name)


def install():
    """Wrap the handlers of ``HANDLED`` in the registry of the Keras 3 converter (once)."""
    from hls4ml.converters.keras_v3._base import registry

    for path in HANDLED:
        handler = registry.get(path)
        if handler is not None and not isinstance(handler, AttachQuantizerOptions):
            registry[path] = AttachQuantizerOptions(handler)


def refusal(kind, settings):
    """Why training has no rule for the quantizer, or None."""
    if settings.get('alpha') not in SCALED_ALPHAS:
        return f'a numeric alpha ({settings.get("alpha")!r}), a scale that is a constant'
    for key in ('scale_axis', 'elements_per_scale', 'min_po2_exponent', 'max_po2_exponent', 'post_training_scale'):
        if settings.get(key) is not None:
            return f'{key}={settings[key]!r}'
    if settings.get('use_stochastic_rounding'):
        return 'stochastic rounding'
    if kind == 'bits' and (not settings.get('keep_negative', True) or settings.get('qnoise_factor', 1.0) != 1.0):
        return 'keep_negative=False or qnoise_factor other than 1'
    if kind == 'binary' and settings.get('use_01'):
        return 'use_01'
    return None


def _trainable_model(node):
    return parse_training_config(node.model.config.config['HLSConfig']).trainable


class FactorizeAlphaForTraining(QKerasFactorizeAlpha):
    """Upstream's ``qkeras_factorize_alpha``, which in a trainable model also records what training needs of the layer it
    splits and gives the scale a type that holds the scales training produces. Any other model is converted as upstream
    does."""

    def transform(self, model, node):
        if not _trainable_model(node):
            return super().transform(model, node)
        hls_config = model.config.config['HLSConfig']
        found = quantizer_settings(
            node.get_attr('depthwise_quantizer' if 'Depthwise' in node.class_name else 'weight_quantizer')
        )
        if found is not None:  # the options the library's get_config leaves out (AttachQuantizerOptions)
            found = (found[0], {**found[1], **(node.get_attr('scale_options') or {})})
        bias_scaled = quantizer_settings(node.get_attr('bias_quantizer')) is not None
        latent_bias = getattr(node.weights['bias'], 'data_unquantized', None)
        if found is not None and layer_trainable(hls_config, node.name, parse_training_config(hls_config)):
            why = refusal(*found) or ('a scale on the bias quantizer' if bias_scaled else None)
            if why is None and node.class_name not in ('Dense', 'Conv1D', 'Conv2D'):
                why = f'a scale on the weights of a {node.class_name} layer'
            if why is not None:
                raise NotImplementedError(
                    f'layer {node.name!r}: training has no rule for its quantizer with {why} (QKeras turns the quantizer of '
                    f"a layer into one with alpha 'auto_po2'; training rules exist for 'auto_po2' and 'auto' without "
                    f'scale_axis, elements_per_scale or stochastic rounding, in Dense, Conv1D and Conv2D layers; see '
                    f'{PLAN}, section 5)'
                )
        use_bias = node.get_attr('use_bias', True)
        trained = layer_trainable(hls_config, node.name, parse_training_config(hls_config))
        done = super().transform(model, node)
        alpha_name = f'{node.name}_alpha'
        if found is None or alpha_name not in model.graph:
            return done
        alpha = model.graph[alpha_name]
        kind, settings = found
        alpha.set_attr('scaled_by', node.name)  # its backward kernel is the one of the normalization layer, scale constant
        alpha.set_attr('use_bias', use_bias)
        # the scale is held in a fixed type: hls4ml's exponent type is as wide as the scales of the initial weights need, and
        # its backward kernels read plain numbers. It holds every power of two of the range and of the scales the layer has
        # now (a layer that is not trained keeps them), and the fraction bits the scales of 'auto' need besides
        training = parse_training_config(hls_config)
        low, high = training.scale_exponents
        scales = np.abs(np.asarray(alpha.get_attr('scale_data'), dtype=np.float64)).reshape(-1)
        scales = scales[scales > 0]
        if scales.size:
            low, high = min(low, int(np.floor(np.log2(scales.min())))), max(high, int(np.ceil(np.log2(scales.max()))))
        integer = max(high + 2, 2)
        precision = FixedPrecisionType(
            width=integer + max(-low, 0) + training.hidden_bits,
            integer=integer,
            signed=True,
            rounding_mode=RoundingMode.RND_CONV,
            saturation_mode=SaturationMode.SAT,
        )
        alpha.set_attr('scale_quantizer', None)
        alpha.add_weights(alpha.get_attr('scale_data'), quantizer=None, precision=precision)
        if trained:
            node.set_attr('scaled_training', {'kind': kind, 'settings': settings, 'alpha_layer': alpha_name})
            node.set_attr('use_bias', False)  # the bias is the ApplyAlpha layer's: this one is zero and stays so
            if latent_bias is not None and hasattr(alpha.weights['bias'], 'data_unquantized'):
                alpha.weights['bias'].data_unquantized = np.asarray(latent_bias)
        return done


def scaled_copy(layer, variable, training):
    """The Rule and the full-precision values of the array of a layer that ``FactorizeAlphaForTraining`` split, and the layer
    that holds the scale array, from the settings recorded on the layer."""
    from hls4ml.trainable.quantized import RESOURCE_AXES, Rule

    record = layer.get_attr('scaled_training')
    kind, settings = record['kind'], record['settings']
    alpha = layer.model.graph[record['alpha_layer']]
    latent = np.asarray(variable.data_unquantized, dtype=np.float64)
    channels = latent.shape[-1]
    transposed = bool(layer.get_attr('_weights_transposed', False))
    if transposed:
        latent = np.transpose(latent, RESOURCE_AXES[latent.ndim])
    low, high = training.scale_exponents
    precision = variable.type.precision
    if kind == 'bits':
        bits, integer = int(settings['bits']), int(settings.get('integer', 0))
        base_integer, base_fraction = integer + 1, bits - integer - 1
    else:
        bits, integer = 1, 0
        base_integer, base_fraction = 2, 0
    scale = alpha.weights['scale']
    scaling = {
        'kind': KINDS[kind],
        'po2': settings['alpha'] == 'auto_po2',
        'bits': bits,
        'levels_integer': integer,
        'unrolls': int(settings.get('number_of_unrolls', 5)),
        'size': int(latent.size),
        'channels': int(channels),
        'transposed': transposed,
        'lowest': low,
        'highest': high,
        'storage': 'xnor' if isinstance(precision, XnorPrecisionType) else 'levels',
        'scale_array': scale.name,
        'scale_type': scale.type.name,
        'integer': max(base_integer + max(high, 0), 1),
        'fraction': base_fraction + max(-low, 0),
    }
    return Rule('scaled', scaling=scaling), latent.reshape(-1)
