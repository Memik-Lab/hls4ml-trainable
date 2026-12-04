"""TANH-BWD-S: the tanh backward kernel on streams, equal to the array kernel bit for bit and to Keras; io_stream networks.

In io_stream the output of the forward pass is cloned as the input of the next layer is, and read back into a flat array
after the forward pass (the output of the model is the ``prediction`` array).
"""

import keras
import numpy as np
import pytest
from test_trainable_tanh_bwd import _data, _keras_tanh_backward, _model, _table, _values
from trainable_harness import Bench
from trainable_utils import run_cpp

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _run(tmp_path, y, g, grad_packet, in_packet, in_grad_t=WIDE):
    n = len(y)
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/tanh_backprop.h"
#include "autograd/tanh_backprop_stream.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {WIDE} grad_t;
    typedef {WIDE} grad_accum_t;
    typedef {in_grad_t} in_grad_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{in_grad_t}, {in_packet}> in_pkt_t;
int main() {{
    double y_in[{n}] = {{{_values(y)}}};
    double g_in[{n}] = {{{_values(g)}}};
    ap_fixed<24, 4> y[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}], gs[{n}];
    for (int i = 0; i < {n}; i++) {{ y[i] = y_in[i]; gy[i] = g_in[i]; }}
    nnet::tanh_backpass<cfg>(gy, gx, y);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n}>(gy, grad_stream);
    nnet::tanh_backpass_stream<cfg>(grad_stream, out_stream, y);
    autograd::stream_to_array<{n}>(out_stream, gs);
    for (int i = 0; i < {n}; i++) printf("%.17g %.17g\\n", (double)gx[i], (double)gs[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, src).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(12, 12), (4, 3), (1, 1), (6, 2)])
def test_the_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    rng = np.random.default_rng(grad_packet)
    x = rng.uniform(-4, 4, 12)
    y = np.round(np.tanh(x) * 2**16) / 2**16
    g = rng.uniform(-1, 1, 12)
    both = _run(tmp_path, y, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()  # the same doubles, bit for bit
    np.testing.assert_allclose(both[:, 1], _keras_tanh_backward(x, g), atol=2.5e-5)


def test_the_twin_converts_to_the_type_of_the_layer_below(tmp_path):
    both = _run(
        tmp_path, np.array([0.0, 0.0, 0.5, 0.0]), np.array([6.0, -6.0, 0.0, 6.0]), 2, 4, 'ap_fixed<8,3,AP_RND,AP_SAT>'
    )
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], [4.0 - 2**-5, -4.0, 0.0, 4.0 - 2**-5], atol=1e-12)


@pytest.mark.parametrize('output', [False, True], ids=['hidden', 'output'])
def test_a_network_with_tanh_trains_like_keras_in_io_stream(tmp_path, output):
    keras.utils.set_random_seed(5)
    model = _model(output)
    model.get_layer('hid').set_weights([np.random.default_rng(5).uniform(-1.5, 1.5, (6, 5)), np.linspace(-1, 1, 5)])
    x, y = _data(5 if output else 2)
    bench = Bench(
        tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=_table, io_type='io_stream'
    )
    result = bench.check('tanh_stream', tier='table', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
