"""GELU-BWD and SWISH-BWD (io_stream): the twins on streams, equal to the array kernels bit for bit; networks in io_stream.

The forward kernels have stream overloads too (nnet_utils/nnet_activation_extra.h), checked against the array forward here.
"""

import keras
import numpy as np
import pytest
from test_trainable_smooth_activation_bwd import FUNCTIONS, TABLE_T, WIDE, _model, _table_config, _values
from trainable_harness import Bench
from trainable_utils import run_cpp

KERNEL_IN = 'ap_fixed<24,10>'


def _run(tmp_path, name, x, g, grad_packet, in_packet, table_size=1024, in_grad_t=WIDE):
    n = len(x)
    hls_name = FUNCTIONS[name][1]
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/smooth_activation_backprop.h"
#include "autograd/smooth_activation_backprop_stream.h"
struct cfg {{
    static const unsigned n_in = {n};
    static const unsigned table_size = {table_size};
    typedef {TABLE_T} table_t;
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{in_grad_t}, {in_packet}> in_pkt_t;
typedef nnet::array<{KERNEL_IN}, {in_packet}> fwd_in_pkt_t;
typedef nnet::array<ap_fixed<40,18>, {in_packet}> fwd_out_pkt_t;
int main() {{
    double x_in[{n}] = {{{_values(x)}}};
    double g_in[{n}] = {{{_values(g)}}};
    {KERNEL_IN} x[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}], gs[{n}];
    ap_fixed<40,18> fa[{n}], fs[{n}];
    for (int i = 0; i < {n}; i++) {{ x[i] = x_in[i]; gy[i] = g_in[i]; }}
    nnet::{hls_name}_backpass<cfg>(gy, gx, x);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n}>(gy, grad_stream);
    nnet::{hls_name}_backpass_stream<cfg>(grad_stream, out_stream, x);
    autograd::stream_to_array<{n}>(out_stream, gs);
    // the forward kernel: array and stream
    nnet::{hls_name}<{KERNEL_IN}, ap_fixed<40,18>, cfg>(x, fa);
    hls::stream<fwd_in_pkt_t> fwd_in("fwd_in");
    hls::stream<fwd_out_pkt_t> fwd_out("fwd_out");
    autograd::array_to_stream<{n}>(x, fwd_in);
    nnet::{hls_name}<fwd_in_pkt_t, fwd_out_pkt_t, cfg>(fwd_in, fwd_out);
    autograd::stream_to_array<{n}>(fwd_out, fs);
    for (int i = 0; i < {n}; i++)
        printf("%.17g %.17g %.17g %.17g\\n", (double)gx[i], (double)gs[i], (double)fa[i], (double)fs[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, src).splitlines()], dtype=float)


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('grad_packet,in_packet', [(12, 12), (4, 3), (1, 1), (6, 2)])
def test_the_twins_equal_the_array_kernels_bit_for_bit(tmp_path, name, grad_packet, in_packet):
    r = FUNCTIONS[name][2]
    rng = np.random.default_rng(grad_packet)
    x = np.round(rng.uniform(-r - 2, r + 2, 12) * 1024) / 1024
    x[0], x[5] = 0.0, r + 1  # the middle of the table and beyond it
    g = rng.uniform(-1, 1, 12)
    both = _run(tmp_path, name, x, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()  # backward: the same doubles
    assert (both[:, 2] == both[:, 3]).all()  # forward: the same doubles


@pytest.mark.parametrize('name', FUNCTIONS)
def test_the_twin_converts_to_the_type_of_the_layer_below(tmp_path, name):
    x, g = np.array([0.5, -0.5, 3.0, 20.0]), np.array([6.0, 6.0, 6.0, 6.0])
    both = _run(tmp_path, name, x, g, 2, 4, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    assert (both[:, 0] == both[:, 1]).all()
    assert both[3, 1] == 4.0 - 2**-5  # slope 1 beyond the table: 6 saturates in the narrow type


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_network_trains_like_keras_in_both_io_types(tmp_path, name, io_type):
    keras.utils.set_random_seed(5)
    model = _model(name)
    model.get_layer('hid').set_weights([np.random.default_rng(5).uniform(-2, 2, (6, 5)), np.linspace(-1.5, 1.5, 5)])
    rng = np.random.default_rng(6)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6, 2)) * 0.3))
    bench = Bench(
        tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=_table_config, io_type=io_type
    )
    result = bench.check(f'{name}_{io_type}', tier='table', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
