"""DENSE-BWD-S: the Dense backward kernel on streams (gradient streams in and out), equal to the array kernel bit for bit."""

import numpy as np
import pytest
from test_trainable_dense_bwd import _data, _keras_batches
from trainable_utils import run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
N_IN, N_OUT = 5, 3
LR = 0.125


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _run(
    tmp_path,
    weights,
    bias,
    batches,
    grad_packet=N_OUT,
    in_packet=N_IN,
    needs_input_grad=True,
    transposed=False,
    trained=True,
):
    """Run the array kernel (cfgA) and the stream twin (cfgB) on the same samples.

    Returns the two sets of gradients for the layer below (None without them), the two weight sets and the two biases."""
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    stored = weights.T if transposed else weights
    in_grad_typedef = f'typedef {WIDE} in_grad_t;' if needs_input_grad else ''
    array_out = 'gxa' if needs_input_grad else '(char *)0'
    stream_out = 'in_stream' if needs_input_grad else 'no_gradient'
    read_back = (
        f'      autograd::stream_to_array<{N_IN}>(in_stream, gxb);\n'
        f'      for (int i = 0; i < {N_IN}; i++) printf("g %.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);\n'
        if needs_input_grad
        else ''
    )
    calls = []
    for x, g in batches:
        for s in range(size):
            update = 'true' if s == size - 1 else 'false'
            calls.append(
                f'    {{ double x_in[{N_IN}] = {{{_values(x[s])}}}; double g_in[{N_OUT}] = {{{_values(g[s])}}};\n'
                f'      for (int i = 0; i < {N_IN}; i++) x[i] = x_in[i];\n'
                f'      for (int j = 0; j < {N_OUT}; j++) gy[j] = g_in[j];\n'
                f'      nnet::dense_backpass<cfgA>(gy, {array_out}, x, wa, ba, {update}, hyper);\n'
                f'      autograd::array_to_stream<{N_OUT}>(gy, grad_stream);\n'
                f'      nnet::dense_backpass_stream<cfgB>(grad_stream, {stream_out}, x, wb, bb, {update}, hyper);\n'
                f'{read_back}    }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/dense_backprop.h"
#include "autograd/stream_adapter.h"
#include "autograd/dense_backprop_stream.h"
typedef {scalar.cpp} opt_scalar_t;
struct base {{
    static const unsigned n_in = {N_IN};
    static const unsigned n_out = {N_OUT};
    static const bool trained = {str(trained).lower()};
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const bool weights_transposed = {str(transposed).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {WIDE} weight_t;
    typedef {WIDE} bias_t;
    typedef {WIDE} grad_t;
    {in_grad_typedef}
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
    double w_in[{N_IN * N_OUT}] = {{{_values(stored)}}};
    double b_in[{N_OUT}] = {{{_values(bias)}}};
    cfgA::weight_t wa[{N_IN * N_OUT}], wb[{N_IN * N_OUT}];
    cfgA::bias_t ba[{N_OUT}], bb[{N_OUT}];
    for (int i = 0; i < {N_IN * N_OUT}; i++) wa[i] = wb[i] = w_in[i];
    for (int j = 0; j < {N_OUT}; j++) ba[j] = bb[j] = b_in[j];
    ap_fixed<24, 12> x[{N_IN}];
    cfgA::grad_t gy[{N_OUT}];
    {'cfgA::in_grad_t gxa[%d], gxb[%d];' % (N_IN, N_IN) if needs_input_grad else ''}
    hls::stream<grad_pkt_t> grad_stream("grad_stream");
    hls::stream<in_pkt_t> in_stream("in_stream");
    autograd::NullStream no_gradient;
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {LR!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int i = 0; i < {N_IN * N_OUT}; i++) printf("w %.17g %.17g\\n", (double)wa[i], (double)wb[i]);
    for (int j = 0; j < {N_OUT}; j++) printf("b %.17g %.17g\\n", (double)ba[j], (double)bb[j]);
}}
"""
    pairs = {'g': [], 'w': [], 'b': []}
    for line in run_cpp(tmp_path, source).splitlines():
        kind, a, b = line.split()
        pairs[kind].append((a, b))
    as_matrix = lambda kind: np.array(pairs[kind], dtype=float)  # noqa: E731
    return pairs, as_matrix('w'), as_matrix('b')


def _identical(pairs):
    return all(a == b for items in pairs.values() for a, b in items)  # the text of %.17g: equal doubles, equal text


@pytest.mark.parametrize('grad_packet,in_packet', [(N_OUT, N_IN), (1, 1), (3, 5)])
def test_the_stream_twin_equals_the_array_kernel_bit_for_bit(tmp_path, grad_packet, in_packet):
    weights, bias, batches = _data(0, 2, 4)
    pairs, _, _ = _run(tmp_path, weights, bias, batches, grad_packet, in_packet)
    assert len(pairs['g']) == 8 * N_IN and _identical(pairs)


def test_the_twin_equals_keras(tmp_path):
    weights, bias, batches = _data(1, 2, 2)
    pairs, w, b = _run(tmp_path, weights, bias, batches)
    want_dx, want_w, want_b = _keras_batches(weights, bias, batches, LR)
    np.testing.assert_allclose(np.array(pairs['g'], dtype=float)[:, 1].reshape(-1, N_IN), want_dx, atol=1e-6)
    np.testing.assert_allclose(w[:, 1].reshape(N_IN, 3), want_w, atol=1e-6)
    np.testing.assert_allclose(b[:, 1], want_b, atol=1e-6)


def test_without_a_gradient_for_the_layer_below(tmp_path):
    weights, bias, batches = _data(2, 1, 2)
    pairs, w, b = _run(tmp_path, weights, bias, batches, needs_input_grad=False)
    assert pairs['g'] == [] and _identical(pairs)
    _, want_w, want_b = _keras_batches(weights, bias, batches, LR)
    np.testing.assert_allclose(w[:, 1].reshape(N_IN, 3), want_w, atol=1e-6)


def test_transposed_weights_and_a_frozen_layer(tmp_path):
    weights, bias, batches = _data(3, 1, 2)
    pairs, w, _ = _run(tmp_path, weights, bias, batches, transposed=True)
    assert _identical(pairs)
    frozen, w, _ = _run(tmp_path, weights, bias, batches, trained=False)
    assert _identical(frozen) and np.allclose(w[:, 1].reshape(N_IN, 3), weights, atol=1e-9)
