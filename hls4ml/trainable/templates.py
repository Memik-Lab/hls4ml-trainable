"""Config and function-call templates of the training firmware, for layers whose forward kernel is ours in a trainable model.

Each template subclasses upstream's and returns upstream's text for a model that is not trainable; the include of our
header is added to the layer only in a trainable model (see ``TrainableActivationFunctionTemplate`` in passes.py for the
same arrangement of the activations).
"""

import re

from hls4ml.backends.template import FunctionCallTemplate, LayerConfigTemplate
from hls4ml.backends.vivado.passes.convolution_templates import Conv2DFunctionTemplate
from hls4ml.backends.vivado.passes.core_templates import (
    DenseConfigTemplate,
    DenseFunctionTemplate,
    LayerNormalizationConfigTemplate,
    LayerNormalizationFunctionTemplate,
    SoftmaxConfigTemplate,
)
from hls4ml.model.layers import LayerNormalization
from hls4ml.trainable.attention import MultiHeadAttention
from hls4ml.trainable.config import parse_training_config


def trainable_model(node):
    return parse_training_config(node.model.config.config['HLSConfig']).trainable


# the Resource strategy's Dense kernels with the weights in RAM, for the layers that are trained
DENSE_RAM_HEADER = 'nnet_utils/nnet_dense_resource_ram.h'


def weights_in_ram(node):
    """Whether ``node`` is a trained Dense layer of the Resource strategy: its update writes the weights, which hls4ml's
    kernels of that strategy hold in ROM."""
    resource = str(node.get_attr('strategy', '')).lower() == 'resource'
    return resource and trainable_model(node) and bool(node.get_attr('trainable'))


class TrainableDenseConfigTemplate(DenseConfigTemplate):
    """Upstream's config of a Dense layer, naming our copy of its Resource kernel (``DENSE_RAM_HEADER``) for a trained
    layer. Everything else (the Latency strategy, a frozen layer, a model that is not trained) is upstream's text."""

    def format(self, node):
        text = super().format(node)
        if weights_in_ram(node):
            text = text.replace('nnet::DenseResource_rf_', 'nnet::DenseResourceRam_rf_')
        return text


class TrainableDenseFunctionTemplate(DenseFunctionTemplate):
    """Upstream's call of a Dense layer, plus the include of our kernels for the layers that use them."""

    def transform(self, model, node):
        if weights_in_ram(node) and DENSE_RAM_HEADER not in node.get_attr('include_header'):
            node.set_attr('include_header', [*node.get_attr('include_header'), DENSE_RAM_HEADER])
        return False  # upstream's template has set the call and the other includes already


# the Conv2D kernel of the Resource strategy of the Vitis backend with the weight memory widened, for trained layers
CONV2D_RAM_HEADER = 'nnet_utils/nnet_conv2d_resource_ram.h'


def convolution_in_ram(node):
    """Whether ``node`` is a trained Conv2D layer of the Resource strategy of the Vitis backend: hls4ml's kernel leaves the
    width of the weight memory to the tool, which gives it one word of one weight when an update writes it."""
    if node.class_name != 'Conv2D' or node.model.config.get_config_value('Backend') != 'Vitis':
        return False
    resource = str(node.get_attr('strategy', '')).lower() == 'resource'
    cl = node.get_attr('data_format') != 'channels_first'
    return resource and cl and trainable_model(node) and bool(node.get_attr('trainable'))


class TrainableConv2DFunctionTemplate(Conv2DFunctionTemplate):
    """Upstream's call of a Conv2D layer, naming our copy of its Resource kernel (``CONV2D_RAM_HEADER``) for a trained
    layer of the Vitis backend. Everything else is as upstream's template wrote it."""

    def transform(self, model, node):
        if convolution_in_ram(node) and CONV2D_RAM_HEADER not in node.get_attr('include_header'):
            node.set_attr('include_header', [*node.get_attr('include_header'), CONV2D_RAM_HEADER])
            call = node.get_attr('function_cpp').replace('nnet::conv_2d_cl<', 'nnet::conv_2d_ram_cl<')
            node.set_attr('function_cpp', call)
        return False  # upstream's template has set the call and the other includes already


class TrainableSoftmaxConfigTemplate(SoftmaxConfigTemplate):
    """Upstream's config of the softmax, with ``x_max - x`` held in a type that saturates in a trainable model.

    The stable softmax holds the distance of a logit to the largest one in ``ufixed<W-1,I-1>`` (the sign of the input
    dropped), with truncation and wrap: a distance of 2^(I-1) or more wraps to a small one, and logits far apart (4, 0, -4
    at ``fixed<8,4>``) came out as (0.5, 0.009, 0.5). The type here is the same but saturates: nothing changes where
    upstream's did not wrap, and a distance beyond the range is the largest one (its exponential is nil). A model that is
    not trained is configured as upstream does."""

    def format(self, node):
        text = super().format(node)
        if not trainable_model(node):
            return text
        text = re.sub(
            r'typedef ap_ufixed<(-?\d+), (-?\d+)> inp_norm_t;',
            r'typedef ap_ufixed<\1, \2, AP_TRN, AP_SAT> inp_norm_t;',
            text,
        )
        if node.get_attr('inv_table_size') is not None:
            # the inverse table has the size of the sizing rule (passes.py); for a signed input upstream gives the exp table
            # the size of the inverse one (at most 2^width), which would grow it too: it keeps the size of TableSize
            entries = int(node.get_attr('table_size', 1024))
            precision = node.get_input_variable().type.precision
            if node.get_attr('implementation') == 'stable' and precision.signed:
                entries = min(entries, 2 ** (precision.width - 1))
            text = re.sub(r'(static const unsigned exp_table_size = )\d+;', rf'\g<1>{entries};', text)
        return text


# LayerNormalization over the features of each token: nnet_utils/nnet_layernorm_train.h. The config struct has the features
# as n_in and the tokens as seq_len (upstream's has the whole tensor as n_in) and the exact epsilon (upstream's is a power of
# ten); the types of the normalized input and of 1/sqrt(var + epsilon) are the accumulator's.
layernorm_train_config_template = """struct config{index} : nnet::layernormalization_config {{
    static const unsigned seq_len = {seq_len};
    static const unsigned n_in = {features};
    static constexpr double epsilon = {epsilon};
    static const unsigned reuse_factor = {reuse};
    typedef {scale_t} scale_t;
    typedef {bias_t} bias_t;
    typedef {accum_t} accum_t;
    typedef {accum_t} xhat_t;
    typedef {accum_t} inv_t;
}};\n"""

layernorm_train_function_template = (
    'nnet::layernormalization<{input_t}, {output_t}, {config}>({input}, {output}, {scale}, {bias});'
)
LAYERNORM_TRAIN_HEADER = 'nnet_utils/nnet_layernorm_train.h'


class TrainableLayerNormalizationConfigTemplate(LayerNormalizationConfigTemplate):
    def format(self, node):
        if not trainable_model(node):
            return super().format(node)
        params = self._default_config_params(node)
        params['scale_t'] = node.get_attr('scale_t').name
        params['bias_t'] = node.get_attr('bias_t').name
        params['accum_t'] = node.get_attr('accum_t').name
        params['features'] = node.get_attr('n_in') // node.get_attr('seq_len')
        params['epsilon'] = repr(float(node.get_attr('epsilon')))
        return layernorm_train_config_template.format(**params)


class TrainableLayerNormalizationFunctionTemplate(LayerNormalizationFunctionTemplate):
    def __init__(self):
        FunctionCallTemplate.__init__(self, LayerNormalization, include_header=[LAYERNORM_TRAIN_HEADER])
        self.template = layernorm_train_function_template

    def transform(self, model, node):
        if not trainable_model(node):
            return False  # upstream's template has set the call and the include already
        return super().transform(model, node)

    def format(self, node):
        params = self._default_function_params(node)
        params['scale'] = node.get_weights('scale').name
        params['bias'] = node.get_weights('bias').name
        return self.template.format(**params)


# MultiHeadAttention (nnet_utils/nnet_mha.h): self-attention with Keras semantics, one layer for the whole block.
mha_config_template = """struct config{index} : nnet::multiheadattention_config {{
    static const unsigned seq_len = {seq_len};
    static const unsigned feature_dim = {feature_dim};
    static const unsigned num_heads = {num_heads};
    static const unsigned head_dim_key = {head_dim_key};
    static const unsigned head_dim_value = {head_dim_value};
    static const unsigned exp_table_size = {exp_table_size};
    static const unsigned exp_range_log2 = {exp_range_log2};
    static const unsigned reuse_factor = {reuse};
    typedef {weight_t.name} weight_t;
    typedef {bias_t.name} bias_t;
    typedef {accum_t.name} accum_t;
    typedef {qkv_t.name} qkv_t;
    typedef {score_t.name} score_t;
    typedef {exp_table_t.name} exp_table_t;
    typedef {inv_t.name} inv_t;
    typedef {prob_t.name} prob_t;
    typedef {o_t.name} o_t;
    typedef {result_t} result_t;
}};\n"""

mha_function_template = (
    'nnet::multiheadattention<{input_t}, {output_t}, {config}>'
    '({input}, {output}, {wq}, {bq}, {wk}, {bk}, {wv}, {bv}, {wo}, {bo});'
)
MHA_HEADER = 'nnet_utils/nnet_mha.h'


class MultiHeadAttentionConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(MultiHeadAttention)
        self.template = mha_config_template

    def format(self, node):
        params = self._default_config_params(node)
        params['result_t'] = node.get_output_variable().type.name
        return self.template.format(**params)


class MultiHeadAttentionFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(MultiHeadAttention, include_header=[MHA_HEADER])
        self.template = mha_function_template

    def format(self, node):
        params = self._default_function_params(node)
        for name, short in MultiHeadAttention._weight_vars:
            params[f'w{short}'] = node.get_weights(f'{name}_weight').name
            params[f'b{short}'] = node.get_weights(f'{name}_bias').name
        return self.template.format(**params)
