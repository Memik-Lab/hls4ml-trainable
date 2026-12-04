"""MHA-CONVERTER and MHA-FWD-P: keras.layers.MultiHeadAttention as one hls4ml layer, and its forward, against Keras.

The converter handles self-attention, ``mha(x, x)`` or ``mha(x, x, x)``, without a mask, over the sequence axis, with the
default output shape; the kernels are flattened to plain matrices in Keras' memory order. The forward is the plugin's
(nnet_utils/nnet_mha.h): projections, scores scaled by 1/sqrt(dk), a softmax whose exponential is a table (``exp_table_size``
entries over [0, 2^exp_range_log2): the half bin is the relative error of a probability), the weighted sum of the values and
the output projection. The plain (non-trained) project of such a model is refused: upstream has no kernel for it.
"""

import keras
import numpy as np
import pytest
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
TOKENS, FEATURES = 5, 6


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _mha(heads=2, key_dim=3, value_dim=None, use_bias=True, tokens=TOKENS, features=FEATURES, **kwargs):
    inp = keras.Input((tokens, features), name='x')
    layer = keras.layers.MultiHeadAttention(
        num_heads=heads, key_dim=key_dim, value_dim=value_dim, use_bias=use_bias, name='mha', **kwargs
    )
    return keras.Model(inp, layer(inp, inp)), layer


def _random_weights(layer, seed=0):
    rng = np.random.default_rng(seed)
    layer.set_weights([rng.uniform(-0.8, 0.8, w.shape) for w in layer.get_weights()])


def _firmware_forward(tmp_path, layer, x, table_size=16384, accum_t=WIDE):
    batch, tokens, features = x.shape
    heads, key_dim, value_dim = layer.num_heads, layer.key_dim, layer.value_dim or layer.key_dim
    w = layer.get_weights()
    names = ['wq', 'bq', 'wk', 'bk', 'wv', 'bv', 'wo', 'bo']
    arrays = ''.join(
        f'    double {name}_in[{w[i].size}] = {{{_values(w[i])}}};\n    cfg::{"weight_t" if name[0] == "w" else "bias_t"} '
        f'{name}[{w[i].size}];\n    for (int i = 0; i < {w[i].size}; i++) {name}[i] = {name}_in[i];\n'
        for i, name in enumerate(names)
    )
    rows = ',\n'.join('{' + _values(sample) + '}' for sample in x)
    n = tokens * features
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_mha.h"
struct cfg : nnet::multiheadattention_config {{
    static const unsigned seq_len = {tokens};
    static const unsigned feature_dim = {features};
    static const unsigned num_heads = {heads};
    static const unsigned head_dim_key = {key_dim};
    static const unsigned head_dim_value = {value_dim};
    static const unsigned exp_table_size = {table_size};
    static const unsigned exp_range_log2 = 4;
    typedef {WIDE} weight_t; typedef {WIDE} bias_t; typedef {accum_t} accum_t; typedef {WIDE} qkv_t; typedef {WIDE} score_t;
    typedef ap_ufixed<32, 1> exp_table_t; typedef ap_ufixed<32, 2> inv_t;
    typedef ap_ufixed<32, 1> prob_t; typedef {WIDE} o_t;
}};
int main() {{
{arrays}    double x_in[{batch}][{n}] = {{{rows}}};
    for (int s = 0; s < {batch}; s++) {{
        ap_fixed<24, 10> x[{n}];
        {WIDE} y[{n}];
        for (int i = 0; i < {n}; i++) x[i] = x_in[s][i];
        nnet::multiheadattention<ap_fixed<24, 10>, {WIDE}, cfg>(x, y, wq, bq, wk, bk, wv, bv, wo, bo);
        for (int i = 0; i < {n}; i++) printf("%.17g ", (double)y[i]);
        printf("\\n");
    }}
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float).reshape(x.shape)


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(),
        dict(heads=1, key_dim=4),
        dict(heads=3, key_dim=2, value_dim=4),
        dict(heads=2, key_dim=3, tokens=7, features=4),
    ],
    ids=['2_heads', '1_head', 'dk_ne_dv', 'T7_D4'],
)
def test_the_forward_matches_keras_to_the_resolution_of_the_exp_table(tmp_path, kwargs):
    model, layer = _mha(**kwargs)
    _random_weights(layer, seed=len(kwargs))
    tokens, features = kwargs.get('tokens', TOKENS), kwargs.get('features', FEATURES)
    x = np.round(np.random.default_rng(1).uniform(-1.5, 1.5, (3, tokens, features)) * 1024) / 1024
    got = _firmware_forward(tmp_path, layer, x)
    # an entry of 16384 over [0, 16) is a bin of 2^-10: a probability is off by at most 0.05 %
    np.testing.assert_allclose(got, np.asarray(model(x)), atol=2e-3)


def test_a_larger_table_is_closer(tmp_path):
    model, layer = _mha()
    _random_weights(layer, seed=3)
    x = np.round(np.random.default_rng(2).uniform(-1.5, 1.5, (3, TOKENS, FEATURES)) * 1024) / 1024
    want = np.asarray(model(x))
    small = np.abs(_firmware_forward(tmp_path, layer, x, table_size=1024) - want).max()
    large = np.abs(_firmware_forward(tmp_path, layer, x, table_size=16384) - want).max()
    assert large < small / 4


def _config(model):
    return tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)


def test_the_converter_makes_one_layer_with_the_kernels_flattened_in_keras_order(tmp_path):
    model, layer = _mha(heads=2, key_dim=3, value_dim=4)
    _random_weights(layer)
    graph = convert(model, _config(model), tmp_path / 'prj')
    mha = next(node for node in graph.get_layers() if node.name == 'mha')
    assert mha.class_name == 'MultiHeadAttention'
    assert [mha.get_attr(key) for key in ('seq_len', 'feature_dim', 'num_heads', 'head_dim_key', 'head_dim_value')] == [
        TOKENS, FEATURES, 2, 3, 4
    ]  # fmt: skip
    w = layer.get_weights()
    for (name, _), kernel, bias in zip((('query', 'q'), ('key', 'k'), ('value', 'v'), ('output', 'o')), w[0::2], w[1::2]):
        np.testing.assert_array_equal(
            mha.get_weights(f'{name}_weight').data,
            kernel.reshape(kernel.shape[0], -1) if name != 'output' else kernel.reshape(-1, kernel.shape[-1]),
        )
        np.testing.assert_array_equal(mha.get_weights(f'{name}_bias').data, bias.reshape(-1))


@pytest.mark.parametrize('call', ['mha(x, x)', 'mha(x, x, x)'])
def test_self_attention_in_both_calling_forms_is_converted(tmp_path, call):
    inp = keras.Input((TOKENS, FEATURES), name='x')
    layer = keras.layers.MultiHeadAttention(num_heads=2, key_dim=3, name='mha')
    out = layer(inp, inp) if call == 'mha(x, x)' else layer(inp, inp, inp)
    model = keras.Model(inp, out)
    graph = convert(model, _config(model), tmp_path / 'prj')
    assert any(node.class_name == 'MultiHeadAttention' for node in graph.get_layers())


def test_cross_attention_is_refused_with_a_message(tmp_path):
    a, b = keras.Input((TOKENS, FEATURES), name='a'), keras.Input((TOKENS, FEATURES), name='b')
    model = keras.Model([a, b], keras.layers.MultiHeadAttention(num_heads=2, key_dim=3, name='mha')(a, b))
    with pytest.raises(Exception, match='self-attention'):
        tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
        convert(model, _config(model), tmp_path / 'prj')


def test_an_attention_without_biases_is_refused_when_the_configuration_is_made():
    model, _ = _mha(use_bias=False)
    with pytest.raises(tcfg.ConfigError, match='use_bias'):
        _config(model)


def test_a_trainable_project_includes_the_kernel_and_a_plain_one_is_refused(tmp_path):
    from hls4ml.utils import config_from_keras_model

    model, _ = _mha()
    graph = convert(model, _config(model), tmp_path / 't')
    mha = next(node for node in graph.get_layers() if node.name == 'mha')
    assert 'nnet::multiheadattention<' in mha.get_attr('function_cpp') and 'nnet_utils/nnet_mha.h' in mha.get_attr(
        'include_header'
    )
    plain = convert(model, config_from_keras_model(model, granularity='name'), tmp_path / 'p')
    with pytest.raises(NotImplementedError, match='Trainable'):
        plain.write()
