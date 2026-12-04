"""MultiHeadAttention for the training firmware: the layer class, the Keras 3 handler and its registration.

hls4ml has no converter for ``keras.layers.MultiHeadAttention`` (its only attention is the HGQ2 one, which decomposes into
EinsumDense, Einsum and Softmax in io_parallel). The firmware keeps the whole block as ONE layer, so that the backward
pass can be one kernel that differentiates through what the forward computed. Self-attention only: ``mha(x, x)``
(query, key and value are the same tensor), without a mask, over the sequence axis, with the default output shape; the
kernels are flattened to plain matrices in Keras' memory order, (D, H, dk) to [D x H dk] and (H, dv, D) to [H dv x D].
"""

import typing
from collections.abc import Sequence

import numpy as np

from hls4ml.converters.keras_v3._base import KerasV3LayerHandler
from hls4ml.model.attributes import Attribute, ConfigurableAttribute, TypeAttribute, WeightAttribute
from hls4ml.model.layers import Layer, register_layer

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor


class MultiHeadAttention(Layer):
    """Multi-head self-attention (query = key = value, no mask), Keras semantics, as one layer.

    The four kernels are plain dense matrices: query, key and value [feature_dim x num_heads * head_dim], output
    [num_heads * head_dim_value x feature_dim]. All of them share the 'weight' and 'bias' types. The exponential of the
    softmax is a table of ``exp_table_size`` entries over ``exp_range_log2`` powers of two (attributes of the layer, not
    the layer's ``table_size``: set them with ``LayerName.<layer>.ExpTableSize`` and ``ExpRangeLog2``).
    """

    _expected_attributes = [
        Attribute('seq_len'),
        Attribute('feature_dim'),
        Attribute('num_heads'),
        Attribute('head_dim_key'),
        Attribute('head_dim_value'),
        ConfigurableAttribute('exp_table_size', default=1024),
        ConfigurableAttribute('exp_range_log2', default=4),
        WeightAttribute('query_weight'),
        WeightAttribute('query_bias'),
        WeightAttribute('key_weight'),
        WeightAttribute('key_bias'),
        WeightAttribute('value_weight'),
        WeightAttribute('value_bias'),
        WeightAttribute('output_weight'),
        WeightAttribute('output_bias'),
        TypeAttribute('weight'),
        TypeAttribute('bias'),
        TypeAttribute('accum'),
        TypeAttribute('qkv'),
        TypeAttribute('score'),
        TypeAttribute('exp_table'),
        TypeAttribute('inv'),
        TypeAttribute('prob'),
        TypeAttribute('o'),
    ]

    _weight_vars = (('query', 'q'), ('key', 'k'), ('value', 'v'), ('output', 'o'))

    def initialize(self):
        shape = [self.attributes['seq_len'], self.attributes['feature_dim']]
        self.add_output_variable(shape)

        for t in ('weight', 'bias', 'qkv', 'score', 'exp_table', 'inv', 'prob', 'o'):
            self._set_type_t(t)
        w_type, b_type = self.get_attr('weight_t'), self.get_attr('bias_t')
        for name, short in self._weight_vars:
            self.add_weights_variable(
                name=f'{name}_weight',
                var_name=f'w{short}{{index}}',
                type_name=w_type.name,
                precision=w_type.precision,
                data=self.get_attr(f'{name}_weight_data'),
            )
            self.add_weights_variable(
                name=f'{name}_bias',
                var_name=f'b{short}{{index}}',
                type_name=b_type.name,
                precision=b_type.precision,
                data=self.get_attr(f'{name}_bias_data'),
            )


class MultiHeadAttentionHandler(KerasV3LayerHandler):
    """``keras.layers.MultiHeadAttention`` as ONE hls4ml MultiHeadAttention layer: self-attention without masks."""

    handles = ('keras.src.layers.attention.multi_head_attention.MultiHeadAttention',)

    def handle(
        self,
        layer: 'keras.layers.MultiHeadAttention',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        from keras import ops

        names = {t.name for t in in_tensors}
        assert len(names) == 1, (
            f'{layer.name}: only self-attention mha(x, x) is supported, got inputs {sorted(names)} '
            '(attention masks are not supported either)'
        )
        assert len(out_tensors) == 1, f'{layer.name}: return_attention_scores is not supported'
        assert getattr(layer, '_output_shape', None) is None, f'{layer.name}: a custom output_shape is not supported'
        attention_axes = getattr(layer, '_attention_axes', None)
        assert attention_axes is None or tuple(attention_axes) in ((1,), (-3,)), (
            f'{layer.name}: only attention over the sequence axis is supported (got {attention_axes})'
        )

        x = in_tensors[0]
        seq_len, feature_dim = (int(d) for d in x.shape[1:])
        heads = int(layer.num_heads)
        key_dim = int(layer.key_dim)
        value_dim = int(layer.value_dim) if layer.value_dim else key_dim

        def as_numpy(value):
            return np.asarray(ops.convert_to_numpy(value), dtype=np.float64)

        def bias_of(dense, n):
            bias = getattr(dense, 'bias', None)
            return as_numpy(bias).reshape(n) if bias is not None else np.zeros(n)

        q, k, v, o = layer._query_dense, layer._key_dense, layer._value_dense, layer._output_dense
        return {
            'class_name': 'MultiHeadAttention',
            'input_keras_tensor_names': [x.name],
            'input_shape': [[seq_len, feature_dim]],
            'seq_len': seq_len,
            'feature_dim': feature_dim,
            'num_heads': heads,
            'head_dim_key': key_dim,
            'head_dim_value': value_dim,
            'query_weight_data': as_numpy(q.kernel).reshape(feature_dim, heads * key_dim),
            'query_bias_data': bias_of(q, heads * key_dim),
            'key_weight_data': as_numpy(k.kernel).reshape(feature_dim, heads * key_dim),
            'key_bias_data': bias_of(k, heads * key_dim),
            'value_weight_data': as_numpy(v.kernel).reshape(feature_dim, heads * value_dim),
            'value_bias_data': bias_of(v, heads * value_dim),
            'output_weight_data': as_numpy(o.kernel).reshape(heads * value_dim, feature_dim),
            'output_bias_data': bias_of(o, feature_dim),
        }


def register_layers():
    register_layer('MultiHeadAttention', MultiHeadAttention)
