"""MHA-FWD-S: multi-head attention forward on streams: the same kernel behind a stream interface (the tensor is buffered
whole: every token attends to all the others), equal to the array forward bit for bit."""

import numpy as np
import pytest
from test_trainable_mha_fwd import WIDE, _mha, _random_weights, _values
from trainable_utils import run_cpp


def _both_forward(tmp_path, layer, x, packet):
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
#include "nnet_utils/nnet_types.h"
#include "nnet_utils/nnet_mha.h"
struct cfg : nnet::multiheadattention_config {{
    static const unsigned seq_len = {tokens};
    static const unsigned feature_dim = {features};
    static const unsigned num_heads = {heads};
    static const unsigned head_dim_key = {key_dim};
    static const unsigned head_dim_value = {value_dim};
    static const unsigned exp_table_size = 4096;
    static const unsigned exp_range_log2 = 4;
    typedef {WIDE} weight_t; typedef {WIDE} bias_t; typedef {WIDE} accum_t; typedef {WIDE} qkv_t; typedef {WIDE} score_t;
    typedef ap_ufixed<32, 1> exp_table_t; typedef ap_ufixed<32, 2> inv_t;
    typedef ap_ufixed<32, 1> prob_t; typedef {WIDE} o_t;
}};
typedef nnet::array<ap_fixed<24, 10>, {packet}> in_pkt_t;
typedef nnet::array<{WIDE}, {packet}> out_pkt_t;
int main() {{
{arrays}    double x_in[{batch}][{n}] = {{{rows}}};
    for (int s = 0; s < {batch}; s++) {{
        ap_fixed<24, 10> x[{n}];
        {WIDE} ya[{n}], ys[{n}];
        for (int i = 0; i < {n}; i++) x[i] = x_in[s][i];
        nnet::multiheadattention<ap_fixed<24, 10>, {WIDE}, cfg>(x, ya, wq, bq, wk, bk, wv, bv, wo, bo);
        hls::stream<in_pkt_t> in_stream("in");
        hls::stream<out_pkt_t> out_stream("out");
        autograd::array_to_stream<{n}>(x, in_stream);
        nnet::multiheadattention<in_pkt_t, out_pkt_t, cfg>(in_stream, out_stream, wq, bq, wk, bk, wv, bv, wo, bo);
        autograd::stream_to_array<{n}>(out_stream, ys);
        for (int i = 0; i < {n}; i++) printf("%.17g %.17g\\n", (double)ya[i], (double)ys[i]);
    }}
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('packet', [6, 3, 1, 30])
def test_the_stream_forward_equals_the_array_forward_bit_for_bit(tmp_path, packet):
    _, layer = _mha()
    _random_weights(layer, seed=2)
    x = np.round(np.random.default_rng(1).uniform(-1.5, 1.5, (2, 5, 6)) * 1024) / 1024
    both = _both_forward(tmp_path, layer, x, packet)
    assert (both[:, 0] == both[:, 1]).all()
