"""EinsumDense: backward through the layer and the batch-end update (autograd/einsum_dense_backprop*.h).

hls4ml lays the layer out as transposes around a Dense kernel for each slice of the contraction, with a kernel of its own
layout (I, C, L1) and a bias that is one value for every element of the output. The kernel trains those arrays as they are
and keeps the elements of the bias that stand for one parameter of the Keras layer together."""

from math import prod

import numpy as np

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, check_strategy, register


@register
class EinsumDenseKind(BackwardKind):
    name = 'einsum_dense'
    classes = ('EinsumDense',)
    includes = ('autograd/einsum_dense_backprop.h',)
    stream_includes = ('autograd/einsum_dense_backprop_stream.h',)

    def check(self, layer):
        check_strategy(layer)
        if str(layer.get_attr('strategy', 'latency')).lower() != 'latency':
            raise UnsupportedLayer('only the Latency strategy of EinsumDense has a backward kernel')

    @staticmethod
    def bias_groups(layer):
        """For each element of hls4ml's bias, the Keras bias parameter it stands for (0 for all when there is no bias)."""
        size = layer.get_attr('n_free_data') * layer.get_attr('n_free_kernel') * layer.get_attr('n_inplace')
        shape = layer.get_attr('train_bias_shape')
        if shape is None:
            return np.zeros(size, dtype=int)
        parameters = np.arange(prod(shape)).reshape(shape)
        groups = np.broadcast_to(parameters, layer.get_attr('out_shape')).transpose(
            np.argsort(layer.get_attr('out_tpose_idxs'))
        )
        return groups.ravel()

    def config_members(self, layer, context):
        n_weights = layer.get_attr('n_inplace') * layer.get_attr('n_contract') * layer.get_attr('n_free_kernel')
        groups = self.bias_groups(layer)
        has_bias = layer.get_attr('train_bias_shape') is not None
        return [
            f'static const int n_weights = {n_weights};',  # the kernel: (I, C, L1)
            f'static const int n_bias = {groups.size};',  # a value for every element of the output
            f'static const int n_rows = {groups.size};',  # the rows of the post-update hook
            f'static const int n_bias_params = {int(groups.max()) + 1};',  # the parameters of the Keras bias
            *([] if has_bias else ['static const bool has_bias = false;']),
        ]

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        weights, bias = layer.get_weights('weight').name, layer.get_weights('bias').name
        groups = self.bias_groups(layer)
        table = f'einsum_bias_group{layer.index}'
        arguments = (
            f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {weights}, {bias}, {table}, apply_update, hyper'
        )
        return [
            f'static const unsigned {table}[{groups.size}] = {{{", ".join(map(str, groups))}}};',
            f'nnet::einsum_dense_backpass{context.suffix}<train_config{layer.index}>({arguments});',
        ]
