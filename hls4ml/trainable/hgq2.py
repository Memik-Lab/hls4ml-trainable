"""HGQ2 layers in a trainable model: the full-precision weights and the widths of their quantizers.

Upstream's converter hands over the quantized kernel and bias of an HGQ2 layer (``qkernel``) as plain weights: the
full-precision values are lost, and so are the width of every element and the modes of the quantizers. A training step needs
both, so the plugin puts a hook on the handlers of the layers it trains through (``AttachTrainingData``, installed by
``install``): it calls the upstream handler and adds to the layer's dictionary ``hgq_training``, {'weight': spec,
'bias': spec}, with ``latent`` (the full-precision values) and ``k``, ``i``, ``f`` (sign, integer and fraction bits of
every element), ``overflow`` and ``round`` (the modes). Nothing else changes: a model that is not trained is converted
as before.

HGQ2 learns the widths while it trains; on the chip they are fixed, and these are the ones the layer has at conversion.
"""

import numpy as np

HANDLED = ('hgq.layers.core.dense.QDense', 'hgq.layers.conv.QConv1D', 'hgq.layers.conv.QConv2D')
PARTS = {'weight': ('kq', 'kernel'), 'bias': ('bq', 'bias')}  # hls4ml's name -> (the layer's quantizer, its variable)


def quantizer_spec(layer, quantizer_name, variable_name):
    quantizer = getattr(layer, quantizer_name, None)
    variable = getattr(layer, variable_name, None)
    if quantizer is None or variable is None:
        return None
    inner = quantizer.quantizer
    k, i, f = (np.asarray(array, dtype=np.float64) for array in inner.kif)
    shape = np.shape(np.asarray(variable))
    return {
        'latent': np.asarray(variable, dtype=np.float64),
        'k': np.broadcast_to(k, shape).copy(),
        'i': np.broadcast_to(i, shape).copy(),
        'f': np.broadcast_to(f, shape).copy(),
        'overflow': inner.overflow_mode,
        'round': inner.round_mode,
    }


class AttachTrainingData:
    """Wraps the handler of an HGQ2 layer: its result, with ``hgq_training`` on the dictionary of the layer."""

    def __init__(self, handler):
        self.handler = handler

    def __call__(self, layer, in_tensors, out_tensors):
        result = self.handler(layer, in_tensors, out_tensors)
        specs = {name: quantizer_spec(layer, *parts) for name, parts in PARTS.items()}
        specs = {name: spec for name, spec in specs.items() if spec is not None}
        for config in result:
            if config.get('name') == layer.name and config.get('class_name') != 'FixedPointQuantizer':
                config['hgq_training'] = specs
        return result

    def __getattr__(self, name):
        return getattr(self.handler, name)


def install():
    """Wrap the handlers of ``HANDLED`` in the registry of the Keras 3 converter (once)."""
    from hls4ml.converters.keras_v3._base import registry

    for path in HANDLED:
        handler = registry.get(path)
        if handler is not None and not isinstance(handler, AttachTrainingData):
            registry[path] = AttachTrainingData(handler)
