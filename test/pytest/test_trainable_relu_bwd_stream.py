"""RELU-BWD-S: the ReLU backward kernel on streams, equal to the array kernel bit for bit and to Keras."""

import numpy as np
import pytest
from test_trainable_relu_bwd import _keras_relu_backward
from trainable_utils import run_cpp

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _run(tmp_path, pre, g, grad_packet, in_packet, in_grad_t=WIDE):
    n = len(pre)
    values = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/relu_backprop.h"
#include "autograd/relu_backprop_stream.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{in_grad_t}, {in_packet}> in_pkt_t;
int main() {{
    double pre_in[{n}] = {{{values(pre)}}};
    double g_in[{n}] = {{{values(g)}}};
    ap_fixed<24, 10> pre[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}], gs[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; gy[i] = g_in[i]; }}
    nnet::relu_backpass<cfg>(gy, gx, pre);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n}>(gy, grad_stream);
    nnet::relu_backpass_stream<cfg>(grad_stream, out_stream, pre);
    autograd::stream_to_array<{n}>(out_stream, gs);
    for (int i = 0; i < {n}; i++) printf("%.17g %.17g\\n", (double)gx[i], (double)gs[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, src).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(12, 12), (4, 3), (1, 1), (6, 2)])
def test_the_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    rng = np.random.default_rng(grad_packet)
    pre = np.round(rng.uniform(-2, 2, 12) * 1024) / 1024
    pre[3] = 0.0  # Keras' derivative at 0 is 0
    g = rng.uniform(-1, 1, 12)
    both = _run(tmp_path, pre, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()  # the same doubles, bit for bit
    np.testing.assert_allclose(both[:, 1], _keras_relu_backward(pre, g), atol=1e-9)


def test_the_twin_converts_to_the_type_of_the_layer_below(tmp_path):
    pre, g = np.array([1.0, -1.0, 2.0, 0.5]), np.array([6.0, 6.0, -6.0, 0.25])
    both = _run(tmp_path, pre, g, 2, 4, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], [4.0 - 2**-5, 0.0, -4.0, 0.25], atol=1e-12)
