"""DWCONV2D-BWD-S: the DepthwiseConv2D backward kernel on streams of packets, equal to the array kernel bit for bit."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_conv2d_bwd import LR, WIDE, _values
from test_trainable_dwconv2d_bwd import _data, _depthwise_geometry, _keras_depthwise_batches, _model
from trainable_harness import Bench
from trainable_utils import compiler, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type


def _both(tmp_path, geometry, weights, bias, batches, grad_packet, in_packet, needs_input_grad=True, has_bias=True):
    """Run the array kernel (cfgA) and its stream twin (cfgB) on the same samples; return both sets of results."""
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    n_chan = geometry['n_chan']
    n_in = geometry['in_height'] * geometry['in_width'] * n_chan
    n_out = geometry['out_height'] * geometry['out_width'] * n_chan
    n_weights = geometry['filt_height'] * geometry['filt_width'] * n_chan
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    calls = []
    for x, g in batches:
        for s in range(size):
            update = 'true' if s == size - 1 else 'false'
            array_out, twin_out, read, print_gx = '(char *)0', 'no_gradient', '', ''
            if needs_input_grad:
                array_out, twin_out = 'gxa', 'in_stream'
                read = f'autograd::stream_to_array<{n_in}>(in_stream, gxb);'
                print_gx = f'for (int i = 0; i < {n_in}; i++) printf("g %.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);'
            calls.append(
                f'    {{ double x_in[{n_in}] = {{{_values(x[s])}}}; double g_in[{n_out}] = {{{_values(g[s])}}};\n'
                f'      for (int i = 0; i < {n_in}; i++) x[i] = x_in[i];\n'
                f'      for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];\n'
                f'      nnet::depthwise_conv2d_backpass<cfgA>(gy, {array_out}, x, wa, ba, {update}, hyper);\n'
                f'      autograd::array_to_stream<{n_out}>(gy, grad_stream);\n'
                f'      nnet::depthwise_conv2d_backpass_stream<cfgB>(grad_stream, {twin_out}, x, wb, bb, {update}, hyper);\n'
                f'      {read} {print_gx} }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/depthwise_conv2d_backprop.h"
#include "autograd/stream_adapter.h"
#include "autograd/depthwise_conv2d_backprop_stream.h"
typedef {scalar.cpp} opt_scalar_t;
struct base {{
{fields}    static const int n_weights = {n_weights};
    static const int n_bias = {n_chan};
    static const int n_rows = {n_chan};
    static const bool has_bias = {str(has_bias).lower()};
    static const bool trained = true;
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {WIDE} weight_t;
    typedef {WIDE} bias_t;
    typedef {WIDE} grad_t;
    {f'typedef {WIDE} in_grad_t;' if needs_input_grad else ''}
    typedef {WIDE} grad_accum_t;
    typedef {WIDE} opt_m_t;
    typedef {WIDE} opt_v_t;
    typedef autograd::Sgd rule_t;
}};
struct cfgA : base {{}};  // two types, so that the two kernels keep separate state
struct cfgB : base {{}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double w_in[{n_weights}] = {{{_values(weights)}}};
    double b_in[{n_chan}] = {{{_values(bias)}}};
    cfgA::weight_t wa[{n_weights}], wb[{n_weights}];
    cfgA::bias_t ba[{n_chan}], bb[{n_chan}];
    for (int i = 0; i < {n_weights}; i++) wa[i] = wb[i] = w_in[i];
    for (int j = 0; j < {n_chan}; j++) ba[j] = bb[j] = b_in[j];
    ap_fixed<24, 12> x[{n_in}];
    cfgA::grad_t gy[{n_out}];
    {'cfgA::in_grad_t gxa[%d], gxb[%d];' % (n_in, n_in) if needs_input_grad else ''}
    hls::stream<grad_pkt_t> grad_stream("grad_stream");
    hls::stream<in_pkt_t> in_stream("in_stream");
    autograd::NullStream no_gradient;
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {LR!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int i = 0; i < {n_weights}; i++) printf("w %.17g %.17g\\n", (double)wa[i], (double)wb[i]);
    for (int j = 0; j < {n_chan}; j++) printf("b %.17g %.17g\\n", (double)ba[j], (double)bb[j]);
}}
"""
    pairs = {'g': [], 'w': [], 'b': []}
    for line in run_cpp(tmp_path, source).splitlines():
        kind, a, b = line.split()
        pairs[kind].append((a, b))
    return pairs


def _identical(pairs):
    return all(a == b for items in pairs.values() for a, b in items)  # the text of %.17g: equal doubles, equal text


@pytest.mark.parametrize('packets', [(3, 3), (1, 1), (3, 15)])  # a packet divides the tensor (75 or 27 values)
@pytest.mark.parametrize('padding,strides', [('same', (1, 1)), ('same', (2, 2)), ('valid', (1, 1))])
def test_the_twin_equals_the_array_kernel_bit_for_bit(tmp_path, packets, padding, strides):
    geometry = _depthwise_geometry(padding=padding, strides=strides)
    weights, bias, batches = _data(0, geometry, 2, 2)
    pairs = _both(tmp_path, geometry, weights, bias, batches, *packets)
    assert pairs['g'] and _identical(pairs)


def test_the_twin_equals_keras(tmp_path):
    geometry = _depthwise_geometry(padding='same', strides=(2, 2))
    weights, bias, batches = _data(1, geometry, 2, 2)
    pairs = _both(tmp_path, geometry, weights, bias, batches, 3, 3)
    want_dx, want_w, want_b = _keras_depthwise_batches(geometry, weights, bias, batches, padding='same')
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_chan']
    np.testing.assert_allclose(np.array(pairs['g'], dtype=float)[:, 1].reshape(-1, n_in), want_dx, atol=1e-6)
    np.testing.assert_allclose(np.array(pairs['w'], dtype=float)[:, 1], want_w, atol=1e-6)
    np.testing.assert_allclose(np.array(pairs['b'], dtype=float)[:, 1], want_b, atol=1e-6)


def test_without_a_gradient_below_and_without_a_bias(tmp_path):
    geometry = _depthwise_geometry()
    weights, bias, batches = _data(2, geometry, 1, 2)
    pairs = _both(tmp_path, geometry, weights, bias, batches, 3, 3, needs_input_grad=False)
    assert pairs['g'] == [] and _identical(pairs)
    zero = np.zeros_like(bias)
    pairs = _both(tmp_path, geometry, weights, zero, batches, 3, 3, has_bias=False)
    assert _identical(pairs) and all(float(b) == 0.0 for _, b in pairs['b'])


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(3)
    rng = np.random.default_rng(3)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 3)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 3, 2)) * 0.2))
    model = _model(strides=2)
    root = tmp_path_factory.mktemp('dw_stream')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_depthwise_network_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_depthwise_network_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'dw/kernel', 'dw/bias', 'pw/kernel', 'out/kernel'} <= set(result['tensors'])
    top = (benches['io_stream'].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'depthwise_conv2d_backpass_stream' in top
