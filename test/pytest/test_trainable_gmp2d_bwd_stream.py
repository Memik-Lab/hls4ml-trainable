"""GMP2D-BWD-S: the global-max-pooling backward kernel on streams, equal to the array kernel bit for bit and to Keras."""

import keras
import numpy as np
import pytest
from test_trainable_gmp2d_bwd import QUANTUM, WIDE, _cnn, _keras_backward
from trainable_harness import Bench
from trainable_utils import run_cpp


def _both(tmp_path, x, g, grad_packet, in_packet):
    height, width, channels = x.shape
    n_in = x.size
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/gmp2d_backprop.h"
#include "autograd/gmp2d_backprop_stream.h"
struct cfg {{
    static const unsigned in_height = {height};
    static const unsigned in_width = {width};
    static const unsigned n_filt = {channels};
    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double x_in[{n_in}] = {{{values(x)}}};
    double g_in[{channels}] = {{{values(g)}}};
    ap_fixed<24, 10> data[{n_in}];
    cfg::grad_t gy[{channels}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int i = 0; i < {n_in}; i++) data[i] = x_in[i];
    for (int c = 0; c < {channels}; c++) gy[c] = g_in[c];
    nnet::gmp2d_backpass<cfg>(gy, gxa, data);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{channels}>(gy, grad_stream);
    nnet::gmp2d_backpass_stream<cfg>(grad_stream, out_stream, data);
    autograd::stream_to_array<{n_in}>(out_stream, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(4, 4), (1, 1), (2, 12)])
def test_the_stream_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    rng = np.random.default_rng(5)
    x = np.round(rng.uniform(-2, 2, (3, 5, 4)) * 1024) / 1024
    x[0, 0, 1] = x[2, 4, 1] = x[:, :, 1].max() + 1  # a tie in one channel
    g = rng.uniform(-1, 1, 4)
    both = _both(tmp_path, x, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(x, g), atol=QUANTUM)


def test_a_cnn_with_global_max_pooling_trains_like_keras_in_io_stream(tmp_path):
    keras.utils.set_random_seed(0)
    model = _cnn()
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 2, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4, io_type='io_stream')
    result = bench.check('cnn_stream', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
