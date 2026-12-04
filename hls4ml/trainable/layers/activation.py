"""Activations of the plain kind: tanh (its derivative is read from the saved output), LeakyReLU, ELU, ThresholdedReLU, SELU,
the hard sigmoid and hard tanh, and the linear one."""

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, register


@register
class TanhKind(BackwardKind):
    name = 'tanh'
    classes = ('Activation',)
    includes = ('autograd/tanh_backprop.h',)
    stream_includes = ('autograd/tanh_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('activation') == 'tanh'

    def saved_inputs(self, layer):
        return ()  # dL/dx = g (1 - y^2) from the output

    def saved_outputs(self, layer):
        return (0,)

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved_output(layer, 0)}'
        return [f'nnet::tanh_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class LeakyReluKind(BackwardKind):
    """LeakyReLU, as the layer (hls4ml: ParametrizedActivation 'leakyrelu') or as Activation('leaky_relu')."""

    name = 'leaky_relu'
    classes = ('ParametrizedActivation',)
    includes = ('autograd/leaky_relu_backprop.h',)
    stream_includes = ('autograd/leaky_relu_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('activation', '').lower() in ('leakyrelu', 'leaky_relu')

    def config_members(self, layer, context):
        return [f'static constexpr double leaky_alpha = {float(layer.get_attr("activ_param", 1.0))!r};']

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::leaky_relu_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class PReluKind(BackwardKind):
    """PReLU: one trained slope per element (hls4ml's forward reads alpha[i] for element i)."""

    name = 'prelu'
    classes = ('PReLU',)
    includes = ('autograd/prelu_backprop.h',)
    stream_includes = ('autograd/prelu_backprop_stream.h',)

    def check(self, layer):
        if layer.get_weights('param').data_length != layer.get_attr('n_in'):
            raise UnsupportedLayer(
                'PReLU with shared axes: hls4ml reads one slope per element, so a layer with fewer slopes than inputs '
                'does not have a forward pass to train'
            )

    def config_members(self, layer, context):
        return [
            'static const int n_weights = n_in;',  # the slopes
            'static const int n_bias = 1;',  # the optimizer is given a dummy bias with a zero gradient
            'static const int n_rows = 1;',
            'static const bool has_bias = false;',
        ]

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        alpha = layer.get_weights('param').name
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {alpha}, apply_update, hyper'
        return [f'nnet::prelu_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class EluKind(BackwardKind):
    """ELU, as the layer (hls4ml: ParametrizedActivation 'elu') or as Activation('elu'): alpha is the layer's literal."""

    name = 'elu'
    classes = ('ParametrizedActivation',)
    includes = ('autograd/elu_backprop.h',)
    stream_includes = ('autograd/elu_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('activation', '').lower() == 'elu'

    def config_members(self, layer, context):
        return [f'static constexpr double elu_alpha = {float(layer.get_attr("activ_param", 1.0))!r};']

    def saved_outputs(self, layer):
        return (0,)  # the slope of the negative side is read from the output

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = (
            f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}, {context.saved_output(layer, 0)}'
        )
        return [f'nnet::elu_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class ThresholdedReluKind(BackwardKind):
    """ThresholdedReLU (Keras' ReLU(threshold=theta); hls4ml: ParametrizedActivation 'thresholdedrelu')."""

    name = 'thresholded_relu'
    classes = ('ParametrizedActivation',)
    includes = ('autograd/thresholded_relu_backprop.h',)
    stream_includes = ('autograd/thresholded_relu_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('activation', '').lower() == 'thresholdedrelu'

    def config_members(self, layer, context):
        return [f'static constexpr double threshold_theta = {float(layer.get_attr("activ_param", 1.0))!r};']

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::thresholded_relu_backpass{context.suffix}<train_config{layer.index}>({arguments});']


class HardActivationKind(BackwardKind):
    """hls4ml's HardActivation: clip(slope x + shift, 0, 1) (hard sigmoid) and 2 clip(...) - 1 (hard tanh)."""

    classes = ('HardActivation',)
    includes = ('autograd/hard_activation_backprop.h',)
    stream_includes = ('autograd/hard_activation_backprop_stream.h',)
    activation = None

    def matches(self, layer):
        return layer.get_attr('activation') == self.activation

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::{self.name}_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class HardSigmoidKind(HardActivationKind):
    name = 'hard_sigmoid'
    activation = 'hard_sigmoid'


@register
class HardTanhKind(HardActivationKind):
    name = 'hard_tanh'
    activation = 'hard_tanh'


@register
class PlainHardTanhKind(BackwardKind):
    """Keras' Activation('hard_tanh') arrives as a plain Activation, whose config has no slope and shift: hls4ml's kernel
    cannot be built from it (the project does not compile), so there is no forward pass to train."""

    name = 'hard_tanh_plain'
    classes = ('Activation',)

    def matches(self, layer):
        return layer.get_attr('activation') == 'hard_tanh'

    def check(self, layer):
        raise UnsupportedLayer(
            "hls4ml cannot build Activation('hard_tanh'): its kernel reads a slope and a shift that the plain activation "
            "config does not have, so the project does not compile; use a HardActivation layer (QKeras' "
            'quantized_hard_tanh) or another activation'
        )


@register
class SeluKind(BackwardKind):
    name = 'selu'
    classes = ('Activation',)
    includes = ('autograd/selu_backprop.h',)
    stream_includes = ('autograd/selu_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('activation') == 'selu'

    def saved_outputs(self, layer):
        return (0,)  # the branch from the input, the value of the negative side from the output

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = (
            f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}, {context.saved_output(layer, 0)}'
        )
        return [f'nnet::selu_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class LinearKind(BackwardKind):
    """A linear Activation that is still in the graph: the identity (hls4ml removes them in its flows: a guard)."""

    name = 'linear'
    classes = ('Activation',)
    identity = True

    def matches(self, layer):
        return layer.get_attr('activation') == 'linear'
