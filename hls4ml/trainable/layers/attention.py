"""MultiHeadAttention: backward through the block and the batch-end update of its four projections
(autograd/mha_backprop*.h). The forward kernel and the layer class are ours (attention.py, templates.py)."""

from hls4ml.trainable.kinds import BackwardKind, register


@register
class MultiHeadAttentionKind(BackwardKind):
    name = 'multiheadattention'
    classes = ('MultiHeadAttention',)
    includes = ('autograd/mha_backprop.h',)
    stream_includes = ('autograd/mha_backprop_stream.h',)

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        weights = ', '.join(
            f'{layer.get_weights(f"{name}_{kind}").name}'
            for name in ('query', 'key', 'value', 'output')
            for kind in ('weight', 'bias')
        )
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {weights}, apply_update, hyper'
        return [f'nnet::multiheadattention_backpass{context.suffix}<train_config{layer.index}>({arguments});']
