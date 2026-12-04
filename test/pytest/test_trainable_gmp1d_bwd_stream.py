"""GMP1D-BWD-S: the global-max-pooling 1D backward kernel on streams, equal to the array kernel bit for bit and to Keras."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_gmp1d_bwd import QUANTUM, WIDE, _keras_backward, _model
from trainable_harness import Bench
from trainable_utils import compiler, run_cpp


def _both(tmp_path, x, g, grad_packet, in_packet):
    tokens, channels = x.shape
    n_in = x.size
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/gmp1d_backprop.h"
#include "autograd/gmp1d_backprop_stream.h"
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
    double x_in[{n_in}] = {{{values(x)}}};
    double g_in[{channels}] = {{{values(g)}}};
    ap_fixed<24, 10> data[{n_in}];
    cfg::grad_t gy[{channels}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int i = 0; i < {n_in}; i++) data[i] = x_in[i];
    for (int c = 0; c < {channels}; c++) gy[c] = g_in[c];
    nnet::gmp1d_backpass<cfg>(gy, gxa, data);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{channels}>(gy, grad_stream);
    nnet::gmp1d_backpass_stream<cfg>(grad_stream, out_stream, data);
    autograd::stream_to_array<{n_in}>(out_stream, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(4, 4), (1, 1), (2, 14)])
def test_the_stream_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    rng = np.random.default_rng(5)
    x = np.round(rng.uniform(-2, 2, (7, 4)) * 1024) / 1024
    x[0, 1] = x[6, 1] = x[:, 1].max() + 1  # a tie in one channel
    g = rng.uniform(-1, 1, 4)
    both = _both(tmp_path, x, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(x, g), atol=QUANTUM)


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model()
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 20)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (20, 2)) * 0.2))
    root = tmp_path_factory.mktemp('gmp1d_stream')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_cnn_with_global_max_pooling_1d_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_cnn_with_global_max_pooling_1d_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
