"""Quantized layers in a trainable model: straight-through training, and what does not yet match the layer's library.

A quantized weight array of a trained layer gets a **hidden copy** of higher precision (``templates/trainable/autograd/
quantized.h``): the update rule works on the copy, which saturates and counts the updates that did, and the array that the
forward and backward passes read is the layer's quantizer applied to it. This is done, in the layers of ``HIDDEN_CLASSES``,
for the quantizers that ``rule_of`` knows: QKeras' ``quantized_bits``, ``binary`` and ``ternary``, and hls4ml's own binary
and ternary quantizers (``BinaryDense`` and ``TernaryDense``).

Elsewhere a model is accepted and trained, but where its step is known to differ from the library's own step, or has not
been shown to equal it, conversion warns and names the layer (``QuantizedTrainingWarning``). Binary and ternary weights
that have no hidden copy, and power-of-two weights, are refused when the project is written (``validate.py``).
"""

import warnings
from dataclasses import dataclass

import numpy as np

from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.quantizers import BinaryQuantizer, QKerasBinaryQuantizer, QKerasQuantizer, Quantizer, TernaryQuantizer
from hls4ml.model.types import (
    ExponentPrecisionType,
    FixedPrecisionType,
    IntegerPrecisionType,
    RoundingMode,
    SaturationMode,
    XnorPrecisionType,
)
from hls4ml.trainable.config import ConfigError, layer_trainable, parse_training_config
from hls4ml.trainable.scaled import scaled_copy

PLAN = 'docs/trainable/QUANTIZED-TRAINING.md'

# the layers whose backward kernel updates one weight array and one bias through the optimizer, as converted
HIDDEN_CLASSES = (
    'Dense',
    'Conv1D',
    'Conv2D',
    'PointwiseConv1D',
    'PointwiseConv2D',
    'DepthwiseConv1D',
    'DepthwiseConv2D',
    'ApplyAlpha',  # the bias of a layer with a scaled quantizer (scaled.py)
)
# how the Resource strategy of the Vivado backend reorders a kernel (backends/vivado/passes/resource_strategy.py)
RESOURCE_AXES = {2: (1, 0), 3: (2, 0, 1), 4: (3, 0, 1, 2)}


def binary_or_ternary(quantizer):
    """Whether a quantizer stores values of one or two bits: upstream's BinaryQuantizer and TernaryQuantizer, and QKeras'."""
    stored = getattr(quantizer, 'hls_type', None)
    if isinstance(stored, XnorPrecisionType):
        return True
    return isinstance(stored, IntegerPrecisionType) and stored.width <= 2


@dataclass(frozen=True, eq=False)
class Rule:
    """What a quantizer does to a hidden value, and what its visible array is like."""

    kind: str  # 'fixed', 'binary' (-1 or 1), 'xnor' (0 for -1, 1), 'ternary', 'hgq' (a width of its own for every element)
    # or 'scaled' (a QKeras quantizer with a scale, see scaled.py)
    quantized: FixedPrecisionType = None  # fixed: the quantizer as a fixed-point type
    threshold: float = 0.5  # ternary: 1 above it, -1 at or below minus it
    inclusive: bool = False  # ternary: 1 also at the threshold (QKeras), not hls4ml's own
    elements: dict = None  # hgq: scale, low, high, modulus (arrays of the weights' layout), rounding and overflow mode
    scaling: dict = None  # scaled: the quantizer and the array of the scales it writes (scaled.py)

    @property
    def integer(self):
        """Integer bits of the visible values, the sign included."""
        if self.kind == 'hgq':
            return self.elements['integer']
        if self.kind == 'scaled':
            return self.scaling['integer']
        return self.quantized.integer if self.kind == 'fixed' else 2

    @property
    def fraction(self):
        if self.kind == 'hgq':
            return self.elements['fraction']
        if self.kind == 'scaled':
            return self.scaling['fraction']
        return self.quantized.width - self.quantized.integer if self.kind == 'fixed' else 0

    def apply(self, values):
        """The visible values for hidden ``values`` (numpy), element by element: the rule of ``hgq``."""
        e = self.elements
        x = np.asarray(values, dtype=np.float64) * e['scale']
        v = {'RND': lambda a: np.floor(a + 0.5), 'TRN': np.floor, 'RND_CONV': np.round}[e['rounding']](x)
        if e['overflow'] == 'WRAP':
            v = v - e['modulus'] * np.floor((v - e['low']) / e['modulus'])
        else:
            v = np.clip(v, e['low'], e['high'])
        return v / e['scale']

    def cpp(self):
        """The members of the quantizer description that depend on the rule (see ``autograd/quantized.h``)."""
        if self.kind == 'fixed':
            saturation = 'AP_SAT_SYM' if self.quantized.saturation_mode == SaturationMode.SAT_SYM else 'AP_SAT'
            rounded = f'ap_fixed<{self.quantized.width},{self.quantized.integer},AP_RND_CONV,{saturation}>'
            body = [
                f'    typedef {rounded} quantized_t;',
                '    template <class T> static T quantize(const stored_t &h, int) { return T(quantized_t(h)); }',
            ]
        elif self.kind == 'hgq':
            return self.hgq_cpp()
        elif self.kind == 'scaled':
            return self.scaled_cpp()
        elif self.kind == 'ternary':
            upper = '>=' if self.inclusive else '>'
            body = [
                '    template <class T> static T quantize(const stored_t &h, int) {',
                '        const double v = (double)h;',
                f'        return T(v {upper} {self.threshold!r} ? 1 : (v <= -{self.threshold!r} ? -1 : 0));',
                '    }',
            ]
        else:
            low = '-1' if self.kind == 'binary' else '0'
            body = [
                '    template <class T> static T quantize(const stored_t &h, int) {',
                f'        return T(h >= stored_t(0) ? 1 : {low});',
                '    }',
            ]
        return body

    def scaled_cpp(self):
        """A quantizer with a scale: ``autograd::scaled_refresh`` (scaled.h) computes the scales and the levels from the
        hidden values after every update and the scales are written to the array of the layer that applies them."""
        c = self.scaling
        scale_array, scale_type = c['scale_array'], c['scale_type']
        stored = 'T(levels()[k] > 0 ? 1 : 0)' if c['storage'] == 'xnor' else 'T(levels()[k])'
        return [
            '    static const bool scaled = true;',
            '    struct scaling {',
            f'        static const int kind = {c["kind"]}, bits = {c["bits"]}, integer = {c["levels_integer"]};',
            f'        static const int unrolls = {c["unrolls"]}, size = {c["size"]}, channels = {c["channels"]};',
            f'        static const bool po2 = {str(c["po2"]).lower()}, transposed = {str(c["transposed"]).lower()};',
            f'        static constexpr double lowest = {float(c["lowest"])!r}, highest = {float(c["highest"])!r};',
            '    };',
            '    static double *levels() { static double values[scaling::size]; return values; }',
            '    static double *scales() { static double values[scaling::channels]; return values; }',
            '    static int refresh(const stored_t *h) {',
            '        const int clipped = autograd::scaled_refresh<scaling>(h, levels(), scales());',
            f'        for (int c = 0; c < scaling::channels; c++) {scale_array}[c] = {scale_type}(scales()[c]);',
            '        return clipped;',
            '    }',
            '    static double scale_of(int k) { return scales()[autograd::scaled_detail::channel_of<scaling>(k)]; }',
            f'    template <class T> static T quantize(const stored_t &, int k) {{ return {stored}; }}',
        ]

    def hgq_cpp(self):
        """HGQ2's quantizer, one width for every element: the hidden value scaled by 2^f, rounded, saturated or wrapped
        into B bits, scaled back. The tables are in the layout of the weight array."""
        e = self.elements
        rounding = {'RND': 'std::floor(x + 0.5)', 'TRN': 'std::floor(x)', 'RND_CONV': 'std::nearbyint(x)'}[e['rounding']]
        tables = []
        for name in ('scale', 'low', 'high', 'modulus', 'active'):
            values = ', '.join(repr(float(v)) for v in e[name].reshape(-1))
            tables.append(f'    static double {name}(int k) {{\n        static const double t[] = {{{values}}};')
            tables.append('        return t[k];\n    }')
        if e['overflow'] == 'WRAP':
            fit = '        v -= modulus(k) * std::floor((v - low(k)) / modulus(k));'
        else:
            fit = '        v = v < low(k) ? low(k) : (v > high(k) ? high(k) : v);'
        body = [
            *tables,
            '    template <class T> static T quantize(const stored_t &h, int k) {',
            '        const double x = (double)h * scale(k);',
            f'        double v = {rounding};',
            fit,
            '        return T(v / scale(k));',
            '    }',
        ]
        everywhere = e['overflow'] == 'WRAP' and bool(e['active'].all())
        if not everywhere:  # no gradient outside the range (the clip of the library), none for an element of no bits
            check = (
                ''
                if e['overflow'] == 'WRAP'
                else '\n        const double x = (double)h * scale(k);\n        return x >= low(k) && x <= high(k);'
            )
            body += [
                '    static const bool masked = true;',
                '    static bool pass(const stored_t &h, int k) {',
                '        if (active(k) == 0) {',
                '            return false;',
                '        }' + (check if check else '\n        return true;'),
                '    }',
            ]
        return body


def _float32(value):
    return float(np.float32(value))


def hgq_rule(spec, transpose=None):
    """The Rule of an HGQ2 quantizer from its per-element widths (arrays ``k``, ``i``, ``f`` of the weights' shape: the sign,
    the integer and the fraction bits), or None for a mode the firmware has no rule for. ``transpose``: the axes in which
    the layer's weights were reordered."""
    rounding = str(spec['round']).removeprefix('S_')
    overflow = str(spec['overflow'])
    if rounding not in ('RND', 'TRN', 'RND_CONV') or overflow not in ('SAT_SYM', 'SAT', 'WRAP'):
        return None
    k, i, f = (np.asarray(spec[key], dtype=np.float64) for key in ('k', 'i', 'f'))
    if transpose is not None:
        k, i, f = (np.transpose(a, transpose) for a in (k, i, f))
    bits = np.maximum(k + i + f, 0.0)
    signed, zero = k > 0, bits == 0
    full = 2.0**bits
    symmetric = 1.0 if overflow == 'SAT_SYM' else 0.0
    low = np.where(signed, -full / 2 + symmetric * (overflow != 'WRAP'), 0.0)
    high = np.where(signed, full / 2 - 1, full - 1)
    elements = {
        'scale': 2.0**f,
        'low': np.where(zero, 0.0, low),
        'high': np.where(zero, 0.0, high),
        'modulus': np.where(zero, 1.0, full),
        'active': np.where(zero, 0.0, 1.0),  # an element of no bits has no gradient, whatever the overflow mode
        'rounding': rounding,
        'overflow': overflow,
        'integer': int(max(1, (k + i)[~zero].max())) if (~zero).any() else 1,  # an element of no bits has sentinel widths
        'fraction': int(max(0, f[~zero].max())) if (~zero).any() else 0,
    }
    return Rule('hgq', elements=elements)


def rule_of(quantizer):
    """The Rule of a quantizer the firmware implements, or None.

    QKeras: ``quantized_bits`` without scaling (the nearest value, ties to even, saturated, symmetrically if asked);
    ``binary`` and ``ternary`` (threshold 0.33 unless given), with ``alpha=1``. A QKeras quantizer with a scale (``alpha``
    'auto', 'auto_po2' or a number, which a layer gives a quantizer of ``alpha=None``) has no rule: hls4ml turns it into
    the layer and an ``ApplyAlpha`` layer, and ``binary`` and ``ternary`` with ``alpha=None`` (not in a layer) have the
    library's gradient ``1 - tanh(w)^2``. hls4ml's own: ``BinaryQuantizer`` and ``TernaryQuantizer`` (threshold 0.5)."""
    if isinstance(quantizer, BinaryQuantizer):
        return Rule('xnor' if quantizer.bits == 1 else 'binary')
    if isinstance(quantizer, TernaryQuantizer):
        return Rule('ternary', threshold=0.5)
    if isinstance(quantizer, QKerasBinaryQuantizer):
        settings = quantizer.qkeras_config['config']
        if settings.get('alpha') != 1 or settings.get('use_01') or settings.get('use_stochastic_rounding'):
            return None
        return Rule('xnor' if quantizer.bits == 1 else 'binary')
    if not isinstance(quantizer, QKerasQuantizer):
        return None
    name, settings = quantizer.qkeras_config.get('class_name'), quantizer.qkeras_config['config']
    if name == 'ternary':
        if settings.get('alpha') != 1 or settings.get('use_stochastic_rounding'):
            return None
        threshold = settings.get('threshold')
        return Rule('ternary', threshold=_float32(0.33 if threshold is None else threshold), inclusive=True)
    if name != 'quantized_bits':
        return None
    bits, integer = int(settings['bits']), int(settings.get('integer', 0))
    plain = (
        settings.get('alpha') in (None, 1)
        and settings.get('keep_negative', True)
        and not settings.get('use_stochastic_rounding', False)
        and settings.get('qnoise_factor', 1.0) == 1.0
        and settings.get('post_training_scale') is None
    )
    if not plain or integer >= bits:
        return None
    saturation = SaturationMode.SAT_SYM if settings.get('symmetric') else SaturationMode.SAT
    return Rule('fixed', FixedPrecisionType(bits, integer + 1, True, RoundingMode.RND_CONV, saturation))


@dataclass
class HiddenCopy:
    """The hidden copy of one weight array of a trained layer."""

    variable: object  # the weight variable the forward pass reads
    which: str  # 'weight' or 'bias'
    rule: Rule  # what the quantizer does
    integer: int  # integer bits of the hidden format, the sign included
    fraction: int  # fraction bits of the hidden format
    latent: np.ndarray  # the full-precision values, in the layout of the weight array

    @property
    def name(self):
        return self.variable.name

    @property
    def lowest(self):
        return -(2.0 ** (self.integer - 1))

    @property
    def highest(self):
        return 2.0 ** (self.integer - 1) - 2.0**-self.fraction

    def initial_values(self):
        """The full-precision values in the hidden format: nearest, ties to even, saturated."""
        step = 2.0**-self.fraction
        return np.clip(np.round(self.latent / step) * step, self.lowest, self.highest)

    def cpp(self):
        """The declarations of the copy, its counter and the description the kernels' ``HiddenCopy`` reads."""
        stored = f'ap_fixed<{self.integer + 1 + self.fraction},{self.integer + 1},AP_RND_CONV,AP_SAT>'
        name, size = self.name, self.variable.data_length
        return [
            f'typedef {stored} {name}_hidden_t;',
            f'{name}_hidden_t {name}_hidden[{size}];',
            f'unsigned int {name}_saturations = 0;',
            f'struct {name}_quantizer {{',
            f'    typedef {name}_hidden_t stored_t;',
            f'    static const int size = {size};',
            f'    static stored_t *hidden() {{ return {name}_hidden; }}',
            f'    static unsigned int &saturations() {{ return {name}_saturations; }}',
            f'    static stored_t lowest() {{ return stored_t({self.lowest!r}); }}',
            f'    static stored_t highest() {{ return stored_t({self.highest!r}); }}',
            *self.rule.cpp(),
            '};',
        ]


def _latent(layer, variable, which):
    """The values before quantization, reordered as the weight array was."""
    latent = np.asarray(variable.data_unquantized, dtype=np.float64)
    if which == 'weight' and layer.get_attr('_weights_transposed', False):
        latent = np.transpose(latent, RESOURCE_AXES[latent.ndim])
    quantized = np.asarray(variable.quantizer(latent), dtype=np.float64)
    if not np.array_equal(quantized.reshape(-1), np.asarray(variable.data, dtype=np.float64).reshape(-1)):
        raise NotImplementedError(
            f'layer {layer.name!r}: {variable.name} is not the quantizer of the full-precision values: hls4ml rescaled the '
            "layer (a QKeras quantizer with a scale, alpha 'auto' or 'auto_po2', which a layer gives the default quantizers "
            'of binary(), ternary() and quantized_bits(), becomes the layer and an ApplyAlpha layer that holds the bias), '
            'and training has no rule for that: give the quantizer alpha=1'
        )
    return latent.reshape(-1)


def _hgq_copy(layer, variable, which, spec):
    """The rule and the latent values of an HGQ2 weight array (``hgq2.py`` attaches them at conversion), checked against the
    weights hls4ml made, or None where the firmware has no rule for the quantizer."""
    axes = None
    latent = np.asarray(spec['latent'], dtype=np.float64)
    if which == 'weight' and layer.get_attr('_weights_transposed', False):
        axes = RESOURCE_AXES[latent.ndim]
        latent = np.transpose(latent, axes)
    rule = hgq_rule(spec, axes)
    if rule is None:
        return None
    if not np.array_equal(rule.apply(latent).reshape(-1), np.asarray(variable.data, dtype=np.float64).reshape(-1)):
        raise NotImplementedError(
            f'layer {layer.name!r}: {variable.name} is not the quantizer of the full-precision values of the HGQ2 layer'
        )
    precision = variable.type.precision
    if isinstance(precision, FixedPrecisionType) and (
        precision.width - precision.integer < rule.fraction or precision.integer < rule.integer
    ):
        raise ConfigError(
            f'layer {layer.name!r}: the type of {variable.name}, {precision}, cannot hold its quantizer, which has up to '
            f'{rule.integer} integer and {rule.fraction} fraction bits: raise LayerName.{layer.name}.Precision.{which}'
        )
    return rule, latent.reshape(-1)


def hidden_copies(model, training):
    """{layer name: [HiddenCopy]} for the weight arrays of trained layers that are trained straight through."""
    layer_configs = model.config.config['HLSConfig'].get('LayerName', {})
    copies = {}
    for layer in model.get_layers():
        if layer.class_name not in HIDDEN_CLASSES or not layer.get_attr('trainable'):
            continue
        own = layer_configs.get(layer.name, {})
        extra_fraction = own.get('HiddenBits', training.hidden_bits)
        extra_integer = own.get('HiddenIntegerBits', training.hidden_integer_bits)
        hgq = layer.get_attr('hgq_training') or {}
        scaled = layer.get_attr('scaled_training')
        for which in ('weight', 'bias'):
            variable = layer.weights.get(which)
            if scaled:
                if which == 'bias':
                    continue  # moved to the ApplyAlpha layer: this one is zero and is not trained (scaled.py)
                rule, latent = scaled_copy(layer, variable, training)
            elif which in hgq:
                made = _hgq_copy(layer, variable, which, hgq[which])
                if made is None:
                    continue
                rule, latent = made
            else:
                rule = rule_of(getattr(variable, 'quantizer', None))
                if rule is None:
                    continue
                latent = _latent(layer, variable, which)
            copy = HiddenCopy(
                variable,
                which,
                rule,
                integer=rule.integer + extra_integer,
                fraction=rule.fraction + extra_fraction,
                latent=latent,
            )
            copies.setdefault(layer.name, []).append(copy)
    return copies


class QuantizedTrainingWarning(UserWarning):
    """Training this layer is not yet known to match the library it comes from."""


def _weight_gaps(layer):
    """The weight quantizers of a trained layer that have no hidden copy: the updates are rounded into their format."""
    names = sorted(
        name
        for name, value in layer.attributes.items()
        if name.endswith('_quantizer')
        and isinstance(value, Quantizer)
        and not binary_or_ternary(value)
        and not isinstance(value.hls_type, ExponentPrecisionType)
        and not (layer.class_name in HIDDEN_CLASSES and rule_of(value) is not None)
    )
    if not names:
        return []
    return [
        f"its {', '.join(names)}: the updates are rounded into the quantizer's own format, which may truncate and wrap, "
        'and the full-precision weights are not kept'
    ]


def _dropped_gaps(layer):
    """Upstream turns a Dense on a tensor of several dimensions (tokens) into a convolution and drops its quantizers."""
    quantized = any(isinstance(value, Quantizer) for name, value in layer.attributes.items() if name.endswith('_quantizer'))
    if layer.class_name != 'Dense' or not quantized or len(layer.get_input_variable().shape) < 2:
        return []
    return [
        'its quantizers, which hls4ml drops when it turns a Dense on tokens into a convolution: the forward pass differs'
    ]


def relu_upper(layer):
    """The largest output of a ``quantized_relu`` activation whose backward pass training follows, or None.

    QKeras' ``quantized_relu(bits, integer)`` clips to [0, 2^integer - 2^(integer - bits)]: its gradient is 1 for x > 0 up to
    that value and 0 beyond. Not covered: a leak, ``use_sigmoid``, an upper bound, stochastic rounding."""
    quantizer = layer.attributes.get('activation_quantizer')
    if not quantizer or quantizer.get('class_name') != 'quantized_relu' or layer.get_attr('activation') != 'relu':
        return None
    settings = quantizer['config']
    plain = (
        not settings.get('negative_slope')
        and not settings.get('use_sigmoid')
        and settings.get('relu_upper_bound') is None
        and not settings.get('use_stochastic_rounding', False)
        and settings.get('qnoise_factor', 1.0) == 1.0
    )
    if not plain:
        return None
    return 2.0 ** int(settings['integer']) - 2.0 ** (int(settings['integer']) - int(settings['bits']))


def _activation_gaps(layer):
    quantizer = layer.attributes.get('activation_quantizer')
    if not quantizer or relu_upper(layer) is not None:
        return []
    return [f'its quantized activation ({quantizer["class_name"]}): the backward pass does not follow the quantizer']


def _hgq2_gaps(layer):
    """Upstream's HGQ2 converter hands over the quantized values as plain weights, without a quantizer; the plugin's hook
    (``hgq2.py``) adds the full-precision values and the widths, which training uses where it has a rule for them."""
    if not str(layer.attributes.get('module', '')).startswith('hgq.'):
        return []
    has_weights = 'weight_data' in layer.attributes or 'depthwise_data' in layer.attributes
    if not has_weights:
        return []
    spec = layer.get_attr('hgq_training') or {}
    if layer.class_name in HIDDEN_CLASSES and spec and all(hgq_rule(part) is not None for part in spec.values()):
        return []
    return [
        'its HGQ2 weights: this layer is trained as plain weights, without the HGQ2 quantizer '
        '(QDense, QConv1D and QConv2D have a hidden copy)'
    ]


class WarnQuantizedTraining(OptimizerPass):
    """Warn, once per layer, where training does not yet match the library. First in the ``convert`` flow: later passes
    remove or rewrite quantized layers. Changes nothing but the mark it leaves."""

    name = 'warn_quantized_training'

    def match(self, node):
        if node.attributes.get('quantized_training_checked'):
            return False
        return parse_training_config(node.model.config.config['HLSConfig']).trainable

    def transform(self, model, node):
        node.set_attr('quantized_training_checked', True)
        hls_config = model.config.config['HLSConfig']
        gaps = _activation_gaps(node) + _dropped_gaps(node)
        if layer_trainable(hls_config, node.name, parse_training_config(hls_config)):
            if not _dropped_gaps(node):
                gaps += _weight_gaps(node)
            gaps += _hgq2_gaps(node)
        for gap in gaps:
            warnings.warn(
                f'layer {node.name!r}: training does not yet match the library for {gap} (see {PLAN})',
                QuantizedTrainingWarning,
                stacklevel=2,
            )
        return False
