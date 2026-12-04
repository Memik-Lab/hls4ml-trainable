"""GELU, swish (SiLU), softplus and softsign: the gradient is multiplied by the derivative of the activation at the
pre-activation.

hls4ml names them 'gelu' and 'silu' (Keras' swish is silu); the forward kernels are ours (nnet_utils/nnet_activation_extra.h:
upstream has none) and so are the backward kernels (autograd/smooth_activation_backprop*.h), both tables over the same bins.
"""

from hls4ml.trainable.kinds import BackwardKind, register


class SmoothActivationKind(BackwardKind):
    classes = ('Activation',)
    includes = ('autograd/smooth_activation_backprop.h',)
    stream_includes = ('autograd/smooth_activation_backprop_stream.h',)
    activation = None  # hls4ml's name of the activation

    def matches(self, layer):
        return layer.get_attr('activation') == self.activation

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::{self.name}_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class GeluKind(SmoothActivationKind):
    name = 'gelu'
    activation = 'gelu'


@register
class SwishKind(SmoothActivationKind):
    name = 'silu'
    activation = 'silu'


class StockTableActivationKind(BackwardKind):
    """Softplus and softsign: hls4ml's own table kernels forward, the derivative from a table over the same bins."""

    classes = ('Activation',)
    includes = ('autograd/stock_table_backprop.h',)
    stream_includes = ('autograd/stock_table_backprop_stream.h',)
    activation = None

    def matches(self, layer):
        return layer.get_attr('activation') == self.activation

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::{self.name}_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class SoftplusKind(StockTableActivationKind):
    name = 'softplus'
    activation = 'softplus'


@register
class SoftsignKind(StockTableActivationKind):
    name = 'softsign'
    activation = 'softsign'
