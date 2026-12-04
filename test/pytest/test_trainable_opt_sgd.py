"""OPT-SGD: plain SGD through the optimizer interface, against keras.optimizers.SGD."""

import keras
import numpy as np
import pytest
from trainable_utils import run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
N_IN, N_OUT = 4, 3


def _keras_steps(weights, bias, grads, rates):
    """The oracle: keras.optimizers.SGD applying each (grad_w, grad_b) with its learning rate."""
    w, b = keras.Variable(weights), keras.Variable(bias)
    optimizer = keras.optimizers.SGD(learning_rate=rates[0])
    for (grad_w, grad_b), rate in zip(grads, rates):
        optimizer.learning_rate = rate
        optimizer.apply_gradients([(keras.ops.convert_to_tensor(grad_w), w), (keras.ops.convert_to_tensor(grad_b), b)])
    return np.array(w), np.array(b)


def _run(tmp_path, weights, bias, grads, rates, weight_t=WIDE, grad_t=WIDE):
    """Run the firmware's SGD for each step; return the weights and bias it holds at the end and the weights before."""
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': rates[0]})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    steps = '\n'.join(
        f'    {{ double gw_in[{N_IN * N_OUT}] = {{{values(gw)}}}; double gb_in[{N_OUT}] = {{{values(gb)}}};\n'
        f'      for (int i = 0; i < {N_IN * N_OUT}; i++) gw[i] = gw_in[i];\n'
        f'      for (int j = 0; j < {N_OUT}; j++) gb[j] = gb_in[j];\n'
        f'      hyper.learning_rate = {rate!r};\n'
        f'      optimizer.update(w, b, gw, gb, hyper); }}'
        for (gw, gb), rate in zip(grads, rates)
    )
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
struct cfg {{ static const int n_in = {N_IN}; static const int n_out = {N_OUT}; }};
typedef {scalar.cpp} opt_scalar_t;
int main() {{
    typedef {weight_t} w_t;
    typedef {grad_t} g_t;
    double w_in[{N_IN * N_OUT}] = {{{values(weights)}}};
    double b_in[{N_OUT}] = {{{values(bias)}}};
    w_t w[{N_IN * N_OUT}], b[{N_OUT}];
    g_t gw[{N_IN * N_OUT}], gb[{N_OUT}];
    for (int i = 0; i < {N_IN * N_OUT}; i++) w[i] = w_in[i];
    for (int j = 0; j < {N_OUT}; j++) b[j] = b_in[j];
    for (int i = 0; i < {N_IN * N_OUT}; i++) printf("%.12f ", (double)w[i]);
    for (int j = 0; j < {N_OUT}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
    autograd::Optimizer<autograd::Sgd, cfg> optimizer;
{steps}
    for (int i = 0; i < {N_IN * N_OUT}; i++) printf("%.12f ", (double)w[i]);
    for (int j = 0; j < {N_OUT}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
}}
"""
    start, end = (np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, src).splitlines())
    return start, end


def _sample(seed, steps, scale=1.0):
    rng = np.random.default_rng(seed)
    weights, bias = rng.uniform(-1, 1, (N_IN, N_OUT)), rng.uniform(-1, 1, N_OUT)
    grads = [(rng.uniform(-scale, scale, (N_IN, N_OUT)), rng.uniform(-scale, scale, N_OUT)) for _ in range(steps)]
    return weights, bias, grads


def test_one_step_equals_keras_sgd(tmp_path):
    weights, bias, grads = _sample(0, 1)
    start, end = _run(tmp_path, weights, bias, grads, [0.125])
    want_w, want_b = _keras_steps(start[: N_IN * N_OUT].reshape(N_IN, N_OUT), start[N_IN * N_OUT :], grads, [0.125])
    np.testing.assert_allclose(end[: N_IN * N_OUT], want_w.ravel(), atol=1e-6)
    np.testing.assert_allclose(end[N_IN * N_OUT :], want_b, atol=1e-6)


def test_the_learning_rate_can_change_between_steps(tmp_path):
    weights, bias, grads = _sample(1, 5)
    rates = [0.125, 0.125, 0.0625, 0.25, 0.03125]
    start, end = _run(tmp_path, weights, bias, grads, rates)
    want_w, want_b = _keras_steps(start[: N_IN * N_OUT].reshape(N_IN, N_OUT), start[N_IN * N_OUT :], grads, rates)
    np.testing.assert_allclose(end[: N_IN * N_OUT], want_w.ravel(), atol=1e-6)
    np.testing.assert_allclose(end[N_IN * N_OUT :], want_b, atol=1e-6)


def test_narrow_types_stay_within_a_quantum_per_step(tmp_path):
    steps = 4
    weights, bias, grads = _sample(2, steps)
    narrow = 'ap_fixed<16,6,AP_RND,AP_SAT>'
    start, end = _run(tmp_path, weights, bias, grads, [0.125] * steps, weight_t=narrow, grad_t=narrow)
    # the oracle sees what the firmware held: the quantized weights and the quantized gradients
    quantize = lambda x: np.round(np.asarray(x) * 2**10) / 2**10  # noqa: E731
    qgrads = [(quantize(gw), quantize(gb)) for gw, gb in grads]
    want_w, want_b = _keras_steps(start[: N_IN * N_OUT].reshape(N_IN, N_OUT), start[N_IN * N_OUT :], qgrads, [0.125] * steps)
    bound = steps * 0.5 * 2**-10 + 1e-6  # each step rounds once to the nearest 2^-10
    assert np.abs(end[: N_IN * N_OUT] - want_w.ravel()).max() <= bound
    assert np.abs(end[N_IN * N_OUT :] - want_b).max() <= bound


def test_the_weight_type_saturates_instead_of_wrapping(tmp_path):
    # ap_fixed<8,3> holds [-4, 4): a weight of 3.9 pushed up by -lr*g = 1.0 stops at the largest value, never wraps
    weights = np.full((N_IN, N_OUT), 3.875)
    bias = np.full(N_OUT, -3.875)
    grads = [(np.full((N_IN, N_OUT), -8.0), np.full(N_OUT, 8.0))]
    narrow = 'ap_fixed<8,3,AP_RND,AP_SAT>'
    _, end = _run(tmp_path, weights, bias, grads, [0.125], weight_t=narrow, grad_t='ap_fixed<16,6,AP_RND,AP_SAT>')
    assert end[: N_IN * N_OUT] == pytest.approx([4.0 - 2**-5] * (N_IN * N_OUT))
    assert end[N_IN * N_OUT :] == pytest.approx([-4.0] * N_OUT)
