"""AVGPOOL2D-BWD-S: the average-pooling backward kernel on streams, equal to the array kernel bit for bit and to Keras."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_avgpool2d_bwd import _cnn, _keras_backward
from test_trainable_maxpool2d_bwd import QUANTUM, WIDE, _geometry
from trainable_harness import Bench
from trainable_utils import compiler, run_cpp


def _both(tmp_path, geometry, g, grad_packet, in_packet):
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_filt']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/avgpool2d_backprop.h"
#include "autograd/stream_adapter.h"
#include "autograd/avgpool2d_backprop_stream.h"
struct cfg {{
{fields}    static const bool count_pad = false;
    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double g_in[{n_out}] = {{{values}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::avgpool2d_backpass<cfg>(gy, gxa);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n_out}>(gy, grad_stream);
    nnet::avgpool2d_backpass_stream<cfg>(grad_stream, out_stream);
    autograd::stream_to_array<{n_in}>(out_stream, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize(
    'pool,strides,padding', [((2, 2), None, 'valid'), ((3, 3), (2, 2), 'same')], ids=['2x2', '3x3_same']
)
@pytest.mark.parametrize('grad_packet,in_packet', [(2, 2), (1, 1)])
def test_the_stream_twin_equals_the_array_kernel_and_keras(tmp_path, pool, strides, padding, grad_packet, in_packet):
    geometry = _geometry(height=6, width=7, channels=2, pool=pool, strides=strides, padding=padding)
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    g = np.random.default_rng(6).uniform(-1, 1, n_out)
    both = _both(tmp_path, geometry, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(geometry, g, padding), atol=8 * QUANTUM)


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 8 * 8 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (8 * 8 * 2, 2)) * 0.1))
    model = _cnn()
    root = tmp_path_factory.mktemp('avgpool_stream')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 0.03}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_cnn_with_average_pooling_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_cnn_with_average_pooling_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
