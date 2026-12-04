"""Conv2D and DepthwiseConv2D layers: backward through the layer and the batch-end update (autograd/*conv2d_backprop*.h)."""

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, bias_members, check_strategy, register


@register
class Conv2DKind(BackwardKind):
    name = 'conv2d'
    classes = ('Conv2D', 'PointwiseConv2D')  # upstream turns a 1x1 convolution into a PointwiseConv2D
    includes = ('autograd/conv2d_backprop.h',)
    stream_includes = ('autograd/conv2d_backprop_stream.h',)

    def check(self, layer):
        check_strategy(layer)
        dilation = layer.get_attr('dilation', 1)
        if any(int(d) != 1 for d in (dilation if isinstance(dilation, (list, tuple)) else [dilation])):
            raise UnsupportedLayer(f'dilation {dilation} is not supported by the Conv2D backward kernel')

    def config_members(self, layer, context):
        members = [
            'static const int n_weights = filt_height * filt_width * n_chan * n_filt;',
            'static const int n_bias = n_filt;',
            'static const int n_rows = n_filt;',  # the rows of the post-update hook
        ]
        if layer.get_attr('_weights_transposed', False):
            members.append('static const bool weights_transposed = true;')  # Resource strategy: (n_filt, kh * kw * n_chan)
        if layer.class_name == 'Conv2D' and str(layer.get_attr('strategy', 'latency')).lower() == 'resource':
            members.append('static const bool serial_weights = true;')  # one memory: one weight a cycle
        return members + bias_members(layer)

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        weights, bias = layer.get_weights('weight').name, layer.get_weights('bias').name
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {weights}, {bias}, apply_update, hyper'
        return [f'nnet::conv2d_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class DepthwiseConv2DKind(BackwardKind):
    name = 'depthwise_conv2d'
    classes = ('DepthwiseConv2D',)
    includes = ('autograd/depthwise_conv2d_backprop.h',)
    stream_includes = ('autograd/depthwise_conv2d_backprop_stream.h',)

    def check(self, layer):
        check_strategy(layer)
        if int(layer.get_attr('depth_multiplier', 1)) != 1:
            raise UnsupportedLayer(
                f'depth multiplier {layer.get_attr("depth_multiplier")} is not supported (the depthwise forward kernel of '
                'hls4ml works with a depth multiplier of 1 only)'
            )
        dilation = layer.get_attr('dilation', 1)
        if any(int(d) != 1 for d in (dilation if isinstance(dilation, (list, tuple)) else [dilation])):
            raise UnsupportedLayer(f'dilation {dilation} is not supported by the DepthwiseConv2D backward kernel')

    def config_members(self, layer, context):
        members = [
            'static const int n_weights = filt_height * filt_width * n_chan;',  # one filter per channel
            'static const int n_bias = n_chan;',
            'static const int n_rows = n_chan;',  # the rows of the post-update hook
        ]
        return members + bias_members(layer)

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        weights, bias = layer.get_weights('weight').name, layer.get_weights('bias').name
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {weights}, {bias}, apply_update, hyper'
        return [f'nnet::depthwise_conv2d_backpass{context.suffix}<train_config{layer.index}>({arguments});']
