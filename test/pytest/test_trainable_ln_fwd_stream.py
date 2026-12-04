"""LN-FWD-S: the LayerNormalization forward on streams (the tensor is buffered whole), equal to the array forward."""

import numpy as np
import pytest
from test_trainable_ln_fwd import WIDE, _inputs, _keras_forward, _values
from trainable_utils import run_cpp


def _both(tmp_path, x, gamma, beta, epsilon, packet):
    batch, tokens, features = x.shape
    n = tokens * features
    rows = ',\n'.join('{' + _values(sample) + '}' for sample in x)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "nnet_utils/nnet_layernorm_train.h"
struct cfg : nnet::layernormalization_config {{
    static const unsigned seq_len = {tokens};
    static const unsigned n_in = {features};
    static constexpr double epsilon = {epsilon!r};
    typedef {WIDE} scale_t; typedef {WIDE} bias_t; typedef {WIDE} accum_t; typedef {WIDE} xhat_t; typedef {WIDE} inv_t;
}};
typedef nnet::array<ap_fixed<24,10>, {packet}> in_pkt_t;
typedef nnet::array<{WIDE}, {packet}> out_pkt_t;
int main() {{
    double x_in[{batch}][{n}] = {{{rows}}};
    double g_in[{features}] = {{{_values(gamma)}}};
    double b_in[{features}] = {{{_values(beta)}}};
    cfg::scale_t scale[{features}];
    cfg::bias_t bias[{features}];
    for (int i = 0; i < {features}; i++) {{ scale[i] = g_in[i]; bias[i] = b_in[i]; }}
    for (int s = 0; s < {batch}; s++) {{
        ap_fixed<24,10> x[{n}];
        {WIDE} ya[{n}], ys[{n}];
        for (int i = 0; i < {n}; i++) x[i] = x_in[s][i];
        nnet::layernormalization<ap_fixed<24,10>, {WIDE}, cfg>(x, ya, scale, bias);
        hls::stream<in_pkt_t> in_stream("in");
        hls::stream<out_pkt_t> out_stream("out");
        autograd::array_to_stream<{n}>(x, in_stream);
        nnet::layernormalization<in_pkt_t, out_pkt_t, cfg>(in_stream, out_stream, scale, bias);
        autograd::stream_to_array<{n}>(out_stream, ys);
        for (int i = 0; i < {n}; i++) printf("%.17g %.17g\\n", (double)ya[i], (double)ys[i]);
    }}
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('packet', [8, 4, 1, 24])
def test_the_stream_forward_equals_the_array_forward_and_keras(tmp_path, packet):
    x, gamma, beta = _inputs(3, (2, 6, 8))
    both = _both(tmp_path, x, gamma, beta, 1e-3, packet)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1].reshape(x.shape), _keras_forward(x, gamma, beta, 1e-3), atol=1e-6)
