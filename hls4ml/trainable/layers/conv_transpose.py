"""Conv1DTranspose and Conv2DTranspose: backward through the layer and the batch-end update
(autograd/conv_transpose_backprop*.h). hls4ml keeps the weights of these layers as a matrix of its own (ordered by the
group of a kernel element in a block of output positions); the kernels train that matrix as it is."""

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, bias_members, register


@register
class ConvTransposeKind(BackwardKind):
    name = 'conv_transpose'
    classes = ('Conv1DTranspose', 'Conv2DTranspose')
    includes = ('autograd/conv_transpose_backprop.h',)
    stream_includes = ('autograd/conv_transpose_backprop_stream.h',)

    def check(self, layer):
        if str(layer.get_attr('strategy', 'latency')).lower() != 'latency':
            raise UnsupportedLayer(
                'only the Latency strategy of a transposed convolution has a backward kernel (the Resource strategy stores '
                'its weight matrix transposed)'
            )

    def config_members(self, layer, context):
        return [
            'static const int n_weights = n_buf * n_filt;',  # the matrix: a row for each channel of each kernel element
            'static const int n_bias = n_filt;',
            'static const int n_rows = n_filt;',  # the rows of the post-update hook
            *bias_members(layer),
        ]

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        weights, bias = layer.get_weights('weight').name, layer.get_weights('bias').name
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {weights}, {bias}, apply_update, hyper'
        return [f'nnet::conv_transpose_backpass{context.suffix}<train_config{layer.index}>({arguments});']
