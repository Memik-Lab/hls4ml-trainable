"""LN-BWD-S (and the io_stream part of LN-FWD-S): the LayerNormalization backward kernel on streams of packets, equal to the
array kernel bit for bit and to Keras, and networks with a normalization trained in io_stream."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_ln_bwd import LR, WIDE, _data, _keras_batches, _model, _train, _values
from trainable_harness import Bench
from trainable_utils import compiler, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type


def _both(tmp_path, tokens, features, epsilon, gamma, beta, batches, grad_packet, in_packet, needs_input_grad=True):
    """Run the array kernel (cfgA) and its stream twin (cfgB) on the same samples; return both sets of results."""
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    n = tokens * features
    calls = []
    for x, g in batches:
        for s in range(size):
            update = 'true' if s == size - 1 else 'false'
            array_out, twin_out, read, print_gx = '(char *)0', 'no_gradient', '', ''
            if needs_input_grad:
                array_out, twin_out = 'gxa', 'in_stream'
                read = f'autograd::stream_to_array<{n}>(in_stream, gxb);'
                print_gx = f'for (int i = 0; i < {n}; i++) printf("g %.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);'
            calls.append(
                f'    {{ double x_in[{n}] = {{{_values(x[s])}}}; double g_in[{n}] = {{{_values(g[s])}}};\n'
                f'      for (int i = 0; i < {n}; i++) {{ x[i] = x_in[i]; gy[i] = g_in[i]; }}\n'
                f'      nnet::layernormalization_backpass<cfgA>(gy, {array_out}, x, sa, ba, {update}, hyper);\n'
                f'      autograd::array_to_stream<{n}>(gy, grad_stream);\n'
                f'      nnet::layernormalization_backpass_stream<cfgB>(\n'
                f'          grad_stream, {twin_out}, x, sb, bb, {update}, hyper);\n'
                f'      {read} {print_gx} }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/layernorm_backprop.h"
#include "autograd/stream_adapter.h"
#include "autograd/layernorm_backprop_stream.h"
typedef {scalar.cpp} opt_scalar_t;
struct base : nnet::layernormalization_config {{
    static const unsigned seq_len = {tokens};
    static const unsigned n_in = {features};
    static constexpr double epsilon = {epsilon!r};
    typedef {WIDE} scale_t; typedef {WIDE} bias_t; typedef {WIDE} accum_t; typedef {WIDE} xhat_t; typedef {WIDE} inv_t;
    static const int n_weights = {features};
    static const int n_bias = {features};
    static const int n_rows = {features};
    static const bool trained = true;
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {WIDE} grad_t;
    {f'typedef {WIDE} in_grad_t;' if needs_input_grad else ''}
    typedef {WIDE} grad_accum_t; typedef {WIDE} opt_m_t; typedef {WIDE} opt_v_t;
    typedef autograd::Sgd rule_t;
}};
struct cfgA : base {{}};
struct cfgB : base {{}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double s_in[{features}] = {{{_values(gamma)}}};
    double b_in[{features}] = {{{_values(beta)}}};
    cfgA::scale_t sa[{features}], sb[{features}];
    cfgA::bias_t ba[{features}], bb[{features}];
    for (int i = 0; i < {features}; i++) {{ sa[i] = sb[i] = s_in[i]; ba[i] = bb[i] = b_in[i]; }}
    ap_fixed<24, 10> x[{n}];
    cfgA::grad_t gy[{n}];
    {'cfgA::in_grad_t gxa[%d], gxb[%d];' % (n, n) if needs_input_grad else ''}
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> in_stream("in");
    autograd::NullStream no_gradient;
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {LR!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int i = 0; i < {features}; i++) printf("w %.17g %.17g\\n", (double)sa[i], (double)sb[i]);
    for (int i = 0; i < {features}; i++) printf("b %.17g %.17g\\n", (double)ba[i], (double)bb[i]);
}}
"""
    pairs = {'g': [], 'w': [], 'b': []}
    for line in run_cpp(tmp_path, source).splitlines():
        kind, a, b = line.split()
        pairs[kind].append((a, b))
    return pairs


def _identical(pairs):
    return all(a == b for items in pairs.values() for a, b in items)


@pytest.mark.parametrize('grad_packet,in_packet', [(8, 8), (1, 1), (4, 24)])
def test_the_stream_twin_equals_the_array_kernel_bit_for_bit(tmp_path, grad_packet, in_packet):
    gamma, beta, batches = _data(0, 6, 8, 2, 4)
    pairs = _both(tmp_path, 6, 8, 1e-3, gamma, beta, batches, grad_packet, in_packet)
    assert len(pairs['g']) == 8 * 48 and _identical(pairs)


def test_the_twin_equals_keras_with_and_without_a_gradient_below(tmp_path):
    gamma, beta, batches = _data(1, 4, 6, 2, 2)
    pairs = _both(tmp_path, 4, 6, 2e-3, gamma, beta, batches, 6, 6)
    want_dx, want_s, want_b = _keras_batches(4, 6, 2e-3, gamma, beta, batches)
    np.testing.assert_allclose(np.array(pairs['g'], dtype=float)[:, 1].reshape(-1, 24), want_dx, atol=1e-6)
    np.testing.assert_allclose(np.array(pairs['w'], dtype=float)[:, 1], want_s, atol=1e-6)
    np.testing.assert_allclose(np.array(pairs['b'], dtype=float)[:, 1], want_b, atol=1e-6)
    none = _both(tmp_path, 4, 6, 2e-3, gamma, beta, batches, 6, 6, needs_input_grad=False)
    assert none['g'] == [] and _identical(none)


def test_a_network_with_layer_normalization_trains_like_keras_in_io_stream(tmp_path):
    result = _train(tmp_path, _model(), io_type='io_stream')
    assert {'ln/kernel', 'ln/bias', 'first/kernel', 'out/kernel'} <= set(result['tensors'])


def test_a_network_with_layer_normalization_trains_in_io_stream_bit_for_bit_like_io_parallel(tmp_path):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 8)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 8, 2)) * 0.2))
    model = _model()
    out = {}
    for io_type in ('io_parallel', 'io_stream'):
        bench = Bench(
            tmp_path / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type=io_type
        )
        out[io_type] = bench.run('equal', epochs=4, seed=3)[1]
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)
