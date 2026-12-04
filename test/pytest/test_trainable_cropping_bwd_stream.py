"""CROP1D-BWD-S and CROP2D-BWD-S: the cropping backward kernels on streams, equal to the array kernels and to Keras."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_cropping_bwd import GEOMETRIES, MODELS, QUANTUM, WIDE, _keras_backward, _sizes, data
from trainable_harness import Bench
from trainable_utils import compiler, run_cpp


def _both(tmp_path, geometry, g, grad_packet, in_packet):
    n_in, n_out = _sizes(geometry)
    kernel = 'cropping2d' if 'in_height' in geometry else 'cropping1d'
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/{kernel}_backprop.h"
#include "autograd/{kernel}_backprop_stream.h"
struct cfg {{
{fields}    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double g_in[{n_out}] = {{{values}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::{kernel}_backpass<cfg>(gy, gxa);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n_out}>(gy, grad_stream);
    nnet::{kernel}_backpass_stream<cfg>(grad_stream, out_stream);
    autograd::stream_to_array<{n_in}>(out_stream, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('name', ['1d', '2d', '2d_one_side'])
@pytest.mark.parametrize('packets', ['channels', 'one', 'wide'])
def test_the_stream_twin_equals_the_array_kernel_bit_for_bit_and_keras(tmp_path, name, packets):
    geometry = GEOMETRIES[name]
    n_in, n_out = _sizes(geometry)
    channels = geometry['n_chan']
    grad_packet, in_packet = {'channels': (channels, channels), 'one': (1, 1), 'wide': (n_out, n_in)}[packets]
    g = np.random.default_rng(5).uniform(-1, 1, n_out)
    both = _both(tmp_path, geometry, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(geometry, g), atol=QUANTUM)


@pytest.fixture(scope='module', params=list(MODELS))
def benches(request, tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    build, features, _ = MODELS[request.param]
    x, y = data(features)
    model = build()
    root = tmp_path_factory.mktemp(f'crop_{request.param}')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_cnn_with_cropping_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_cnn_with_cropping_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
