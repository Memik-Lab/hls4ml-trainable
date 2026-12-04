"""Embedding: the gradient of the outputs is summed into the rows of the table that read them, and the table is trained
(templates/trainable/autograd/embedding_backprop*.h)."""

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, register


@register
class EmbeddingKind(BackwardKind):
    name = 'embedding'
    classes = ('Embedding',)
    includes = ('autograd/embedding_backprop.h',)
    stream_includes = ('autograd/embedding_backprop_stream.h',)

    def check(self, layer):
        source = layer.get_input_node()
        if source is None or source.class_name != 'Input':
            raise UnsupportedLayer(
                f'its indices come from layer {None if source is None else source.name!r}, not from the model input: an '
                'index has no gradient, so nothing could be trained above it'
            )

    def config_members(self, layer, context):
        return [
            'static const int n_weights = vocab_size * n_out;',  # the table
            'static const int n_bias = 1;',  # the optimizer is given a dummy bias with a zero gradient
            'static const int n_rows = 1;',
            'static const bool has_bias = false;',
        ]

    def backward_call(self, layer, context):
        walk = context.walk
        table = layer.get_weights('embeddings').name
        arguments = f'{walk.grad_out(layer)}, {context.saved(layer, 0)}, {table}, apply_update, hyper'
        return [f'nnet::embedding_backpass{context.suffix}<train_config{layer.index}>({arguments});']
