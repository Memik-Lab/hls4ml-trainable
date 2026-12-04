"""OPT-ADAM: Adam through the optimizer interface in Keras' form (epsilon added to sqrt(v)), against keras Adam."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
SECOND_MOMENT = 'ap_fixed<72,16,AP_RND,AP_SAT>'  # the default of opt_v (config.SECOND_MOMENT_PRECISION)
N_IN, N_OUT = 4, 3
TIER = TIERS['wide']


def _keras_steps(weights, bias, grads, rates, **adam):
    """The oracle: keras.optimizers.Adam applying each (grad_w, grad_b) with its learning rate."""
    # in double precision: Keras computes 1 - beta_2^t in the dtype of the variable, and in float32 that is 3e-5 off at t = 1
    w, b = keras.Variable(weights, dtype='float64'), keras.Variable(bias, dtype='float64')
    optimizer = keras.optimizers.Adam(learning_rate=rates[0], **adam)
    for (grad_w, grad_b), rate in zip(grads, rates):
        optimizer.learning_rate = rate
        optimizer.apply_gradients(
            [
                (keras.ops.convert_to_tensor(grad_w, dtype='float64'), w),
                (keras.ops.convert_to_tensor(grad_b, dtype='float64'), b),
            ]
        )
    return np.array(w), np.array(b)


def _run(tmp_path, weights, bias, grads, rates, weight_t=WIDE, grad_t=WIDE, v_t=SECOND_MOMENT, **adam):
    """Run the firmware's Adam for each step; return the weights and bias before and after."""
    params = tcfg.normalize_optimizer({'name': 'Adam', 'learning_rate': rates[0], **adam})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('Adam', params))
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
#include "autograd/adam.h"
struct cfg {{
    static const int n_in = {N_IN};
    static const int n_out = {N_OUT};
    typedef {WIDE} opt_m_t;
    typedef {v_t} opt_v_t;
}};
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
    hyper.beta_1 = {adam.get('beta_1', 0.9)!r}; hyper.beta_2 = {adam.get('beta_2', 0.999)!r};
    hyper.epsilon = {adam.get('epsilon', 1e-7)!r};
    static autograd::Optimizer<autograd::Adam, cfg> optimizer;
{steps}
    for (int i = 0; i < {N_IN * N_OUT}; i++) printf("%.12f ", (double)w[i]);
    for (int j = 0; j < {N_OUT}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
}}
"""
    start, end = (np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, src).splitlines())
    return start, end


def _sample(seed, steps, scale=0.5):
    rng = np.random.default_rng(seed)
    weights, bias = rng.uniform(-1, 1, (N_IN, N_OUT)), rng.uniform(-1, 1, N_OUT)
    grads = [(rng.uniform(-scale, scale, (N_IN, N_OUT)), rng.uniform(-scale, scale, N_OUT)) for _ in range(steps)]
    return weights, bias, grads


def _compare(start, end, grads, rates, **adam):
    """The firmware against Keras at the wide tier: errors of at most 1e-4 of the largest update. Keras itself holds beta
    as float32 (1 - beta_2 is off by 1e-5 relative), so it is 2e-6 from exact Adam here: tighter is not meaningful."""
    want_w, want_b = _keras_steps(start[: N_IN * N_OUT].reshape(N_IN, N_OUT), start[N_IN * N_OUT :], grads, rates, **adam)
    for got, want, before in (
        (end[: N_IN * N_OUT], want_w.ravel(), start[: N_IN * N_OUT]),
        (end[N_IN * N_OUT :], want_b, start[N_IN * N_OUT :]),
    ):
        update = np.abs(want - before).max()
        assert np.abs(got - want).max() <= TIER * update, (np.abs(got - want).max(), update)


def test_eight_steps_equal_keras_adam(tmp_path):
    weights, bias, grads = _sample(0, 8)
    start, end = _run(tmp_path, weights, bias, grads, [0.01] * 8)
    _compare(start, end, grads, [0.01] * 8)


def test_a_48_bit_second_moment_cannot_follow_small_gradients(tmp_path):
    # why opt_v defaults to 72 bits: (1 - beta_2) g^2 = 1e-9 is four quanta of a 32-fractional-bit format, and smaller
    # gradients make it zero, so the step becomes alpha m / epsilon: a jump of the size of the weights instead of lr
    weights, bias, grads = _sample(1, 1, scale=1e-3)
    start, end = _run(tmp_path, weights, bias, grads, [0.02], v_t=WIDE)
    want_w, _ = _keras_steps(start[: N_IN * N_OUT].reshape(N_IN, N_OUT), start[N_IN * N_OUT :], grads, [0.02])
    assert np.abs(end[: N_IN * N_OUT] - want_w.ravel()).max() > 0.1


def test_the_first_step_applies_the_bias_correction(tmp_path):
    # at step 1, m_hat / sqrt(v_hat) is g / |g|: the update is lr per weight, whatever the size of g
    weights, bias, _ = _sample(1, 1)
    rng = np.random.default_rng(11)  # gradients between 1e-4 and 1e-3 in size, either sign: sqrt(v) stays far above epsilon
    grads = [
        (rng.choice([-1, 1], (N_IN, N_OUT)) * rng.uniform(1e-4, 1e-3, (N_IN, N_OUT)), rng.choice([-1, 1], N_OUT) * 5e-4)
    ]
    start, end = _run(tmp_path, weights, bias, grads, [0.02])
    # lr, less the share of the denominator that is epsilon (sqrt(v) is 3e-6 at the smallest gradient: epsilon is 3% of it)
    np.testing.assert_allclose(np.abs(end - start)[: N_IN * N_OUT], 0.02, rtol=5e-2)
    _compare(start, end, grads, [0.02])


@pytest.mark.parametrize('epsilon', [1e-7, 1e-3, 0.1])
def test_epsilon_is_added_to_the_square_root_as_keras_does(tmp_path, epsilon):
    weights, bias, grads = _sample(2, 6, scale=0.2)
    start, end = _run(tmp_path, weights, bias, grads, [0.05] * 6, epsilon=epsilon)
    _compare(start, end, grads, [0.05] * 6, epsilon=epsilon)


def test_other_decay_rates_and_a_learning_rate_that_changes(tmp_path):
    weights, bias, grads = _sample(3, 6)
    rates = [0.05, 0.05, 0.025, 0.1, 0.0125, 0.05]
    start, end = _run(tmp_path, weights, bias, grads, rates, beta_1=0.8, beta_2=0.99)
    _compare(start, end, grads, rates, beta_1=0.8, beta_2=0.99)


def test_narrow_weights_stay_within_a_quantum_per_step(tmp_path):
    narrow = 'ap_fixed<16,6,AP_RND,AP_SAT>'
    weights, bias, grads = _sample(4, 5)
    start, end = _run(tmp_path, weights, bias, grads, [0.01] * 5, weight_t=narrow)
    # the weights are rounded to 2^-10 at every step (the update does not depend on them): half a quantum per step at most
    want_w, want_b = _keras_steps(start[: N_IN * N_OUT].reshape(N_IN, N_OUT), start[N_IN * N_OUT :], grads, [0.01] * 5)
    assert np.abs(end[: N_IN * N_OUT] - want_w.ravel()).max() <= 5 * 0.5 * 2**-10 + 1e-6
    assert np.abs(end[N_IN * N_OUT :] - want_b).max() <= 5 * 0.5 * 2**-10 + 1e-6


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    optimizer = {'name': 'Adam', 'learning_rate': 0.01}
    return Bench(tmp_path_factory.mktemp('adam'), _model(), x, y, optimizer, batch_size=4)


def test_a_network_trains_like_keras_with_adam(bench):
    result = bench.check('adam', tier='wide', epochs=8, seed=1)
    assert result['passed'], result['tensors']


def test_resuming_from_a_dump_restarts_the_moments(bench):
    # the dumps hold the weights only: Adam restarts its moments and its step count, so a resumed run is close
    # to the uninterrupted one but not equal to it
    _, whole = bench.run('adam_whole', epochs=4, shuffle=0)
    _, first = bench.run('adam_first', epochs=2, shuffle=0)
    _, second = bench.run('adam_second', epochs=2, shuffle=0, weights=first / 'weights_final')
    got = bench.weights(second / 'weights_final')
    want = bench.weights(whole / 'weights_final')
    differences = [np.abs(got[layer][name] - want[layer][name]).max() for layer in want for name in want[layer]]
    assert max(differences) > 1e-6
    assert max(differences) < 0.05
