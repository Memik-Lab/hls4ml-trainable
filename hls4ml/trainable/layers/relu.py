"""ReLU and ReLU6: the gradient passes where the input was in the linear part (autograd/relu*_backprop*.h)."""

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, register
from hls4ml.trainable.quantized import relu_upper


@register
class ReluKind(BackwardKind):
    name = 'relu'
    classes = ('Activation',)
    includes = ('autograd/relu_backprop.h',)
    stream_includes = ('autograd/relu_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('activation') == 'relu'

    def config_members(self, layer, context):
        upper = relu_upper(layer)  # a quantized_relu: the gradient is zero above its largest output
        return [] if upper is None else [f'static constexpr double relu_upper = {upper!r};']

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::relu_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class Relu6Kind(BackwardKind):
    name = 'relu6'
    classes = ('Activation',)
    includes = ('autograd/relu6_backprop.h',)
    stream_includes = ('autograd/relu6_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('activation') == 'relu6'

    def check(self, layer):
        # the project would not compile: the Vivado backend has no stream version of its relu6 forward kernel
        if layer.model.config.get_config_value('IOType') == 'io_stream':
            raise UnsupportedLayer(
                "Activation('relu6') has no io_stream forward kernel in hls4ml's Vivado backend, so a project with it does "
                'not compile (the backward twin autograd/relu6_backprop_stream.h is ready for when it has); use io_parallel '
                'or another activation'
            )

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::relu6_backpass{context.suffix}<train_config{layer.index}>({arguments});']
