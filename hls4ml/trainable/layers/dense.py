"""Dense layers: backward through the layer and the batch-end update (templates/trainable/autograd/dense_backprop*.h)."""

from hls4ml.trainable.kinds import BackwardKind, bias_members, check_strategy, register


@register
class DenseKind(BackwardKind):
    name = 'dense'
    classes = ('Dense',)
    includes = ('autograd/dense_backprop.h',)
    stream_includes = ('autograd/dense_backprop_stream.h',)

    def check(self, layer):
        check_strategy(layer)

    def config_members(self, layer, context):
        # Resource strategy stores the weights transposed (n_out, n_in): the kernel reads them in that order
        transposed = ['static const bool weights_transposed = true;'] if layer.get_attr('_weights_transposed', False) else []
        if str(layer.get_attr('strategy', 'latency')).lower() == 'resource':
            transposed.append('static const bool serial_weights = true;')  # one memory: one weight a cycle
        return transposed + bias_members(layer)

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none  # the layer reads the model input: no gradient to pass on
        weights, bias = layer.get_weights('weight').name, layer.get_weights('bias').name
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {weights}, {bias}, apply_update, hyper'
        return [f'nnet::dense_backpass{context.suffix}<train_config{layer.index}>({arguments});']
