"""BatchNormalization in inference mode: backward through the layer and the batch-end update
(templates/trainable/autograd/batchnorm_backprop*.h).

hls4ml folds the statistics of a Keras BatchNormalization into a per-channel scale and bias; these are what is trained."""

from hls4ml.trainable.kinds import BackwardKind, bias_members, register


@register
class BatchNormalizationKind(BackwardKind):
    name = 'batchnorm'
    classes = ('BatchNormalization',)
    includes = ('autograd/batchnorm_backprop.h',)
    stream_includes = ('autograd/batchnorm_backprop_stream.h',)

    def config_members(self, layer, context):
        # the forward config has n_scale_bias (a channel per element after a Dense layer, else n_filt) and no n_out
        return [
            'static const int n_weights = n_scale_bias;',  # the scale
            'static const int n_bias = n_scale_bias;',
            'static const int n_rows = n_scale_bias;',  # the rows of the post-update hook
        ]

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        scale, bias = layer.get_weights('scale').name, layer.get_weights('bias').name
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {scale}, {bias}, apply_update, hyper'
        return [f'nnet::batchnorm_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class ApplyAlphaKind(BatchNormalizationKind):
    """The ``ApplyAlpha`` layer after a layer with a scaled QKeras quantizer (scaled.py): ``y = scale x + bias``, the kernel
    of the normalization layer. The scale is a constant of the step: the optimizer is handed a zero gradient for it, and
    the hidden copy of the layer before writes it after each update. An ``ApplyAlpha`` layer of any other origin has no
    backward kernel."""

    name = 'applyalpha'
    classes = ('ApplyAlpha',)

    def matches(self, layer):
        return layer.get_attr('scaled_by') is not None

    def config_members(self, layer, context):
        return [*super().config_members(layer, context), 'static const bool train_scale = false;', *bias_members(layer)]


@register
class LayerNormalizationKind(BackwardKind):
    """LayerNormalization over the features of each token (nnet_layernorm_train.h, autograd/layernorm_backprop*.h).

    The training config struct (templates.py) has the features as ``n_in``; the scale and the bias are trained."""

    name = 'layernorm'
    classes = ('LayerNormalization',)
    includes = ('autograd/layernorm_backprop.h',)
    stream_includes = ('autograd/layernorm_backprop_stream.h',)

    def config_members(self, layer, context):
        return [
            'static const int n_weights = n_in;',  # the scale: one per feature
            'static const int n_bias = n_in;',
            'static const int n_rows = n_in;',  # the rows of the post-update hook
        ]

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        scale, bias = layer.get_weights('scale').name, layer.get_weights('bias').name
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {scale}, {bias}, apply_update, hyper'
        return [f'nnet::layernormalization_backpass{context.suffix}<train_config{layer.index}>({arguments});']
