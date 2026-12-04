"""MAXPOOL2D-BWD-S: the max-pool backward kernel on streams of packets, equal to the array kernel and Keras."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_maxpool2d_bwd import QUANTUM, WIDE, _cnn, _geometry, _keras_backward, _sample
from trainable_harness import Bench
from trainable_utils import compiler, run_cpp


def _both(tmp_path, geometry, x, g, grad_packet, in_packet):
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_filt']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/maxpool2d_backprop.h"
#include "autograd/stream_adapter.h"
#include "autograd/maxpool2d_backprop_stream.h"
struct cfg {{
{fields}    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double x_in[{n_in}] = {{{values(x)}}};
    double g_in[{n_out}] = {{{values(g)}}};
    ap_fixed<24, 12> data[{n_in}];
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int i = 0; i < {n_in}; i++) data[i] = x_in[i];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::maxpool2d_backpass<cfg>(gy, gxa, data);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n_out}>(gy, grad_stream);
    nnet::maxpool2d_backpass_stream<cfg>(grad_stream, out_stream, data);
    autograd::stream_to_array<{n_in}>(out_stream, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(2, 2), (1, 1), (18, 72)])
def test_the_stream_twin_equals_the_array_kernel_bit_for_bit_and_keras(tmp_path, grad_packet, in_packet):
    geometry = _geometry()
    x, g = _sample(3, geometry)
    both = _both(tmp_path, geometry, x, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(geometry, x, g), atol=QUANTUM)


def test_overlapping_windows_and_padding_on_streams(tmp_path):
    geometry = _geometry(height=5, width=7, pool=(3, 3), strides=(2, 2), padding='same')
    x, g = _sample(4, geometry)
    both = _both(tmp_path, geometry, x, g, geometry['n_filt'], geometry['n_filt'])
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(geometry, x, g, 'same'), atol=QUANTUM)


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 8 * 8 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (8 * 8 * 2, 2)) * 0.1))
    model = _cnn()
    root = tmp_path_factory.mktemp('maxpool_stream')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_cnn_with_max_pooling_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_cnn_with_max_pooling_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
