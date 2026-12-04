"""ZeroPadding1D and ZeroPadding2D: the gradient of the padded border is dropped (autograd/zeropad*d_backprop*.h)."""

from hls4ml.trainable.kinds import BackwardKind, register


@register
class ZeroPad2DKind(BackwardKind):
    name = 'zeropad2d'
    classes = ('ZeroPadding2D',)
    includes = ('autograd/zeropad2d_backprop.h',)
    stream_includes = ('autograd/zeropad2d_backprop_stream.h',)

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::zeropad2d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class ZeroPad1DKind(BackwardKind):
    """The ZeroPadding1D that upstream inserts before a valid 1D convolution in io_stream (the 2D kernel, height 1)."""

    name = 'zeropad1d'
    classes = ('ZeroPadding1D',)
    includes = ('autograd/zeropad1d_backprop.h',)
    stream_includes = ('autograd/zeropad1d_backprop_stream.h',)

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::zeropad1d_backpass{context.suffix}<train_config{layer.index}>({arguments});']
