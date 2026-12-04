"""GAP1D-BWD-S: the global-average-pooling-1D backward kernel on streams, equal to the array kernel bit for bit and Keras."""

import keras
import numpy as np
import pytest
from test_trainable_gap1d_bwd import QUANTUM, WIDE, _keras_backward, _model
from trainable_harness import Bench
from trainable_utils import run_cpp


def _both(tmp_path, tokens, channels, g, grad_packet, in_packet):
    n_in = tokens * channels
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/gap1d_backprop.h"
#include "autograd/gap1d_backprop_stream.h"
struct cfg {{
    static const unsigned n_in = {tokens};
    static const unsigned n_filt = {channels};
    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double g_in[{channels}] = {{{values}}};
    cfg::grad_t gy[{channels}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int c = 0; c < {channels}; c++) gy[c] = g_in[c];
    nnet::gap1d_backpass<cfg>(gy, gxa);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{channels}>(gy, grad_stream);
    nnet::gap1d_backpass_stream<cfg>(grad_stream, out_stream);
    autograd::stream_to_array<{n_in}>(out_stream, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(4, 4), (1, 1), (2, 14)])
def test_the_stream_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    g = np.random.default_rng(5).uniform(-1, 1, 4)
    both = _both(tmp_path, 7, 4, g, grad_packet, in_packet)  # 7 tokens: not a power of two
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(7, 4, g), atol=QUANTUM)


def test_a_cnn_with_global_average_pooling_1d_trains_like_keras_in_io_stream(tmp_path):
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 20)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (20, 2)) * 0.2))
    bench = Bench(tmp_path, _model(), x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type='io_stream')
    result = bench.check('cnn1d_stream', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
