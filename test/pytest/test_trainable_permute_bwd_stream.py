"""PERMUTE-BWD-S: the Permute backward kernel on streams, equal to the array kernel bit for bit and to Keras."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_permute_bwd import CASES, MODELS, QUANTUM, WIDE, _keras_backward, data, transpose_config
from trainable_harness import Bench
from trainable_utils import compiler, run_cpp


def _both(tmp_path, shape, perm, g, grad_packet, in_packet):
    n = int(np.prod(shape))
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/permute_backprop.h"
#include "autograd/permute_backprop_stream.h"
{transpose_config(shape, perm)}
struct cfg : cfg_base {{
    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double g_in[{n}] = {{{values}}};
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gxa[{n}], gxb[{n}];
    for (int j = 0; j < {n}; j++) gy[j] = g_in[j];
    nnet::permute_backpass<cfg>(gy, gxa);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n}>(gy, grad_stream);
    nnet::permute_backpass_stream<cfg>(grad_stream, out_stream);
    autograd::stream_to_array<{n}>(out_stream, gxb);
    for (int i = 0; i < {n}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('name', ['transpose_2d', 'three_axes_rotate', 'swap_last_two', 'reverse'])
@pytest.mark.parametrize('packets', ['one', 'last_axis', 'whole'])
def test_the_stream_twin_equals_the_array_kernel_bit_for_bit_and_keras(tmp_path, name, packets):
    shape, perm = CASES[name]
    n = int(np.prod(shape))
    grad_packet, in_packet = {
        'one': (1, 1),
        'last_axis': (shape[perm[-1]], shape[-1]),  # the packets of the output of the layer, and of its input
        'whole': (n, n),
    }[packets]
    g = np.random.default_rng(5).uniform(-1, 1, n)
    both = _both(tmp_path, shape, perm, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(shape, perm, g), atol=QUANTUM)


@pytest.fixture(scope='module', params=list(MODELS))
def benches(request, tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    build, features, _ = MODELS[request.param]
    x, y = data(features)
    model = build()
    root = tmp_path_factory.mktemp(f'permute_{request.param}')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_model_with_permute_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_model_with_permute_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
