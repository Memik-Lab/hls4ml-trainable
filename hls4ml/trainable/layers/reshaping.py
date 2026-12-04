"""Layers that move values around: UpSampling (the gradient summed over each block), Cropping and Permute (put back)."""

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, register


@register
class UpsampleKind(BackwardKind):
    name = 'upsample'
    classes = ('Resize',)
    includes = ('autograd/upsample_backprop.h',)
    stream_includes = ('autograd/upsample_backprop_stream.h',)

    def check(self, layer):
        if layer.get_attr('algorithm', 'nearest') != 'nearest':
            raise UnsupportedLayer(
                f'only nearest-neighbour upsampling has a backward kernel, not {layer.get_attr("algorithm")!r} interpolation'
            )

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::upsample_backpass{context.suffix}<train_config{layer.index}>({arguments});']


class _CroppingKind(BackwardKind):
    """The dual of ZeroPadding: the gradient of the cropped border is zero, the rest goes back where it came from."""

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::{self.name}_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class Cropping2DKind(_CroppingKind):
    name = 'cropping2d'
    classes = ('Cropping2D',)
    includes = ('autograd/cropping2d_backprop.h',)
    stream_includes = ('autograd/cropping2d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('data_format', 'channels_last') == 'channels_last'


@register
class Cropping1DKind(_CroppingKind):
    """Cropping1D (no data_format in hls4ml: channels last): the Cropping2D kernel on a config of height 1."""

    name = 'cropping1d'
    classes = ('Cropping1D',)
    includes = ('autograd/cropping1d_backprop.h',)
    stream_includes = ('autograd/cropping1d_backprop_stream.h',)


@register
class PermuteKind(BackwardKind):
    """Permute (hls4ml's Transpose layer, any permutation of the axes): the gradient goes back through the permutation."""

    name = 'permute'
    classes = ('Transpose',)
    includes = ('autograd/permute_backprop.h',)
    stream_includes = ('autograd/permute_backprop_stream.h',)

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::permute_backpass{context.suffix}<train_config{layer.index}>({arguments});']
