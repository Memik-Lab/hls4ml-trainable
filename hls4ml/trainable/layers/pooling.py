"""Pooling layers: the gradient routed through the window (templates/trainable/autograd/*pool*_backprop*.h)."""

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, register


def _check_stream_padding(layer):
    """hls4ml's stream kernels of 1D pooling assert that there is no padding: a project with it stops in the forward pass."""
    padded = layer.get_attr('pad_left', 0) or layer.get_attr('pad_right', 0)
    if padded and layer.model.config.get_config_value('IOType') == 'io_stream':
        raise UnsupportedLayer(
            "hls4ml's io_stream kernel of 1D pooling asserts that there is no padding (padding='valid'), so the forward "
            "pass of this layer does not run; use io_parallel or padding='valid'"
        )


@register
class MaxPool2DKind(BackwardKind):
    name = 'maxpool2d'
    classes = ('Pooling2D',)
    includes = ('autograd/maxpool2d_backprop.h',)
    stream_includes = ('autograd/maxpool2d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('pool_op') == 'Max' and layer.get_attr('data_format', 'channels_last') == 'channels_last'

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::maxpool2d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class GlobalAveragePooling2DKind(BackwardKind):
    name = 'gap2d'
    classes = ('GlobalPooling2D',)
    includes = ('autograd/gap2d_backprop.h',)
    stream_includes = ('autograd/gap2d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('pool_op') == 'Average' and layer.get_attr('data_format', 'channels_last') == 'channels_last'

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::gap2d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class GlobalMaxPooling2DKind(BackwardKind):
    """GlobalMaxPooling2D: the gradient goes to the positions of the maximum, shared equally among ties as Keras does."""

    name = 'gmp2d'
    classes = ('GlobalPooling2D',)
    includes = ('autograd/gmp2d_backprop.h',)
    stream_includes = ('autograd/gmp2d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('pool_op') == 'Max' and layer.get_attr('data_format', 'channels_last') == 'channels_last'

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::gmp2d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class GlobalAveragePooling1DKind(BackwardKind):
    """GlobalAveragePooling1D: the GlobalAveragePooling2D kernel on a config of height 1."""

    name = 'gap1d'
    classes = ('GlobalPooling1D',)
    includes = ('autograd/gap1d_backprop.h',)
    stream_includes = ('autograd/gap1d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('pool_op') == 'Average'

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::gap1d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class GlobalMaxPooling1DKind(BackwardKind):
    """GlobalMaxPooling1D: the GlobalMaxPooling2D kernel on a config of height 1 (ties share the gradient, as in Keras)."""

    name = 'gmp1d'
    classes = ('GlobalPooling1D',)
    includes = ('autograd/gmp1d_backprop.h',)
    stream_includes = ('autograd/gmp1d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('pool_op') == 'Max'

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::gmp1d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class MaxPool1DKind(BackwardKind):
    """MaxPooling1D: the MaxPooling2D kernel on a config of height 1."""

    name = 'maxpool1d'
    classes = ('Pooling1D',)
    includes = ('autograd/maxpool1d_backprop.h',)
    stream_includes = ('autograd/maxpool1d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('pool_op') == 'Max' and layer.get_attr('data_format', 'channels_last') == 'channels_last'

    def check(self, layer):
        _check_stream_padding(layer)

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved(layer, 0)}'
        return [f'nnet::maxpool1d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class AvgPool1DKind(BackwardKind):
    """AveragePooling1D: the AveragePooling2D kernel on a config of height 1."""

    name = 'avgpool1d'
    classes = ('Pooling1D',)
    includes = ('autograd/avgpool1d_backprop.h',)
    stream_includes = ('autograd/avgpool1d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('pool_op') == 'Average' and layer.get_attr('data_format', 'channels_last') == 'channels_last'

    def check(self, layer):
        _check_stream_padding(layer)

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::avgpool1d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class AvgPool2DKind(BackwardKind):
    name = 'avgpool2d'
    classes = ('Pooling2D',)
    includes = ('autograd/avgpool2d_backprop.h',)
    stream_includes = ('autograd/avgpool2d_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('pool_op') == 'Average' and layer.get_attr('data_format', 'channels_last') == 'channels_last'

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}'
        return [f'nnet::avgpool2d_backpass{context.suffix}<train_config{layer.index}>({arguments});']
