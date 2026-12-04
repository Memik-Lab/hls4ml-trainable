"""LEAKYRELU-SELU-LINEAR-BWD-S: the twins of the LeakyReLU and SELU kernels on streams, equal to the array kernels bit
for bit and to Keras, and the networks in io_stream (the saved output of SELU is cloned as a saved input is)."""

import keras
import numpy as np
import pytest
from test_trainable_leaky_selu_linear_bwd import (
    SELU_ALPHA,
    SELU_LAMBDA,
    WIDE,
    _activation_model,
    _keras_backward,
    _selu_table,
    _values,
)
from trainable_harness import Bench
from trainable_utils import run_cpp


def _program(kernel, extra_cfg, n, grad_packet, in_packet, call, arrays, in_grad_t=WIDE):
    return f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/{kernel}_backprop.h"
#include "autograd/{kernel}_backprop_stream.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {WIDE} grad_t;
    typedef {WIDE} grad_accum_t;
    typedef {in_grad_t} in_grad_t;
{extra_cfg}
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{in_grad_t}, {in_packet}> in_pkt_t;
int main() {{
{arrays}
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}], gs[{n}];
    for (int i = 0; i < {n}; i++) gy[i] = g_in[i];
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n}>(gy, grad_stream);
    {call}
    autograd::stream_to_array<{n}>(out_stream, gs);
    for (int i = 0; i < {n}; i++) printf("%.17g %.17g\\n", (double)gx[i], (double)gs[i]);
}}
"""


def _run_leaky(tmp_path, pre, g, grad_packet, in_packet, alpha=0.25):
    n = len(pre)
    arrays = f"""
    double pre_in[{n}] = {{{_values(pre)}}};
    double g_in[{n}] = {{{_values(g)}}};
    ap_fixed<24, 10> pre[{n}];
    for (int i = 0; i < {n}; i++) pre[i] = pre_in[i];"""
    call = """nnet::leaky_relu_backpass<cfg>(gy, gx, pre);
    nnet::leaky_relu_backpass_stream<cfg>(grad_stream, out_stream, pre);"""
    extra = f'    typedef ap_fixed<32,8,AP_RND,AP_SAT> param_t;\n    static constexpr double leaky_alpha = {alpha!r};'
    src = _program('leaky_relu', extra, n, grad_packet, in_packet, call, arrays)
    return np.array([line.split() for line in run_cpp(tmp_path, src).splitlines()], dtype=float)


def _run_selu(tmp_path, pre, out, g, grad_packet, in_packet):
    n = len(pre)
    arrays = f"""
    double pre_in[{n}] = {{{_values(pre)}}};
    double out_in[{n}] = {{{_values(out)}}};
    double g_in[{n}] = {{{_values(g)}}};
    ap_fixed<24, 10> pre[{n}];
    ap_fixed<24, 6> out[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; out[i] = out_in[i]; }}"""
    call = """nnet::selu_backpass<cfg>(gy, gx, pre, out);
    nnet::selu_backpass_stream<cfg>(grad_stream, out_stream, pre, out);"""
    src = _program('selu', '', n, grad_packet, in_packet, call, arrays)
    return np.array([line.split() for line in run_cpp(tmp_path, src).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(12, 12), (4, 3), (1, 1), (6, 2)])
def test_the_leaky_relu_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    rng = np.random.default_rng(grad_packet)
    pre = np.round(rng.uniform(-3, 3, 12) * 1024) / 1024
    pre[2] = 0.0
    g = rng.uniform(-1, 1, 12)
    both = _run_leaky(tmp_path, pre, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    oracle = _keras_backward(keras.layers.LeakyReLU(negative_slope=0.25, dtype='float64'), pre, g)
    np.testing.assert_allclose(both[:, 1], oracle, atol=2**-20)


@pytest.mark.parametrize('grad_packet,in_packet', [(12, 12), (4, 3), (1, 1), (6, 2)])
def test_the_selu_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    rng = np.random.default_rng(grad_packet)
    pre = np.round(rng.uniform(-5, 3, 12) * 1024) / 1024
    out = np.round(SELU_LAMBDA * np.where(pre > 0, pre, SELU_ALPHA * np.expm1(pre)) * 2**16) / 2**16
    g = rng.uniform(-1, 1, 12)
    both = _run_selu(tmp_path, pre, out, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    oracle = _keras_backward(keras.layers.Activation('selu', dtype='float64'), pre, g)
    np.testing.assert_allclose(both[:, 1], oracle, atol=2**-15)


@pytest.mark.parametrize(
    'layer,edit,tier',
    [
        (keras.layers.LeakyReLU(negative_slope=0.25, name='act'), None, 'wide'),
        (keras.layers.Activation('selu', name='act'), _selu_table, 'table'),
    ],
    ids=['leaky_relu', 'selu'],
)
def test_a_network_trains_like_keras_in_io_stream(tmp_path, layer, edit, tier):
    keras.utils.set_random_seed(5)
    model = _activation_model(layer)
    model.get_layer('hid').set_weights([np.random.default_rng(5).uniform(-2, 2, (6, 5)), np.linspace(-1.5, 1.5, 5)])
    rng = np.random.default_rng(6)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6, 2)) * 0.3))
    bench = Bench(
        tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=edit, io_type='io_stream'
    )
    result = bench.check('act_stream', tier=tier, epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
