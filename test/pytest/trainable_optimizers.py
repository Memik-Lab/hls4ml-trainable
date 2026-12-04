"""Unit-test helpers shared by the tests of the update rules: Keras as the oracle, the firmware's rule in a small program."""

import keras
import numpy as np
from trainable_oracle import TIERS
from trainable_utils import run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type, rule_cpp, rule_header

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
SECOND_MOMENT = 'ap_fixed<72,16,AP_RND,AP_SAT>'  # the default of opt_v
N_IN, N_OUT = 4, 3
HYPER_FIELDS = {
    'learning_rate': 'learning_rate',
    'beta_1': 'beta_1',
    'beta_2': 'beta_2',
    'epsilon': 'epsilon',
    'momentum': 'momentum',
    'rho': 'rho',
    'initial_accumulator_value': 'initial_accumulator',
}


def keras_steps(name, params, weights, bias, grads, rates):
    """The oracle: the Keras optimizer applying each (grad_w, grad_b), with its learning rate; in double precision."""
    w, b = keras.Variable(weights, dtype='float64'), keras.Variable(bias, dtype='float64')
    optimizer = getattr(keras.optimizers, name)(
        learning_rate=rates[0], **{k: v for k, v in params.items() if k != 'learning_rate'}
    )
    to_tensor = lambda array: keras.ops.convert_to_tensor(array, dtype='float64')  # noqa: E731
    for (grad_w, grad_b), rate in zip(grads, rates):
        optimizer.learning_rate = rate
        optimizer.apply_gradients([(to_tensor(grad_w), w), (to_tensor(grad_b), b)])
    return np.array(w), np.array(b)


def firmware_steps(
    tmp_path,
    name,
    params,
    weights,
    bias,
    grads,
    rates,
    weight_t=WIDE,
    grad_t=WIDE,
    m_t=WIDE,
    v_t=SECOND_MOMENT,
    n_weights=None,
    n_bias=None,
):
    """Run the firmware's rule for each step; return the weights and the bias before and after (flattened together).

    ``n_weights`` and ``n_bias`` give the config the counts of a layer that is not a plain Dense (see OPT-CENTRAL)."""
    optimizer = tcfg.normalize_optimizer({'name': name, 'learning_rate': rates[0], **params})
    optimizer.pop('name')
    config = tcfg.OptimizerConfig(name, optimizer)
    scalar = derive_scalar_type(config)
    count_w, count_b = weights.size, bias.size
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    hyper = ''.join(
        f'    hyper.{field} = {optimizer.get(key, 0.0)!r};\n'
        for key, field in HYPER_FIELDS.items()
        if key != 'learning_rate'
    )
    counts = (f'    static const int n_weights = {n_weights};\n' if n_weights else '') + (
        f'    static const int n_bias = {n_bias};\n' if n_bias else ''
    )
    steps = '\n'.join(
        f'    {{ double gw_in[{count_w}] = {{{values(gw)}}}; double gb_in[{count_b}] = {{{values(gb)}}};\n'
        f'      for (int i = 0; i < {count_w}; i++) gw[i] = gw_in[i];\n'
        f'      for (int j = 0; j < {count_b}; j++) gb[j] = gb_in[j];\n'
        f'      hyper.learning_rate = {rate!r};\n'
        f'      optimizer.update(w, b, gw, gb, hyper); }}'
        for (gw, gb), rate in zip(grads, rates)
    )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/optimizer.h"
#include "{rule_header(config)}"
struct cfg {{
    static const int n_in = {N_IN};
    static const int n_out = {N_OUT};
{counts}    typedef {m_t} opt_m_t;
    typedef {v_t} opt_v_t;
}};
typedef {scalar.cpp} opt_scalar_t;
int main() {{
    typedef {weight_t} w_t;
    typedef {grad_t} g_t;
    double w_in[{count_w}] = {{{values(weights)}}};
    double b_in[{count_b}] = {{{values(bias)}}};
    w_t w[{count_w}], b[{count_b}];
    g_t gw[{count_w}], gb[{count_b}];
    for (int i = 0; i < {count_w}; i++) w[i] = w_in[i];
    for (int j = 0; j < {count_b}; j++) b[j] = b_in[j];
    for (int i = 0; i < {count_w}; i++) printf("%.12f ", (double)w[i]);
    for (int j = 0; j < {count_b}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
    autograd::Hyper<opt_scalar_t> hyper;
{hyper}    static autograd::Optimizer<{rule_cpp(config)}, cfg> optimizer;
{steps}
    for (int i = 0; i < {count_w}; i++) printf("%.12f ", (double)w[i]);
    for (int j = 0; j < {count_b}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
}}
"""
    start, end = (np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, source).splitlines())
    return start, end


def random_problem(seed, steps, shape=(N_IN, N_OUT), scale=0.5):
    rng = np.random.default_rng(seed)
    weights, bias = rng.uniform(-1, 1, shape), rng.uniform(-1, 1, shape[-1])
    grads = [(rng.uniform(-scale, scale, shape), rng.uniform(-scale, scale, shape[-1])) for _ in range(steps)]
    return weights, bias, grads


def assert_matches_keras(
    tmp_path, name, params, steps=8, rates=None, tier='wide', seed=0, shape=(N_IN, N_OUT), scale=0.5, **types
):
    """The firmware's rule equals Keras' after ``steps`` updates: errors of at most the tier's share of the largest update.

    Keras holds some hyper-parameters as float32, so it is a few 1e-6 from exact arithmetic: the check is at a tier."""
    rates = rates or [params.get('learning_rate', 0.01)] * steps
    weights, bias, grads = random_problem(seed, steps, shape, scale)
    start, end = firmware_steps(tmp_path, name, params, weights, bias, grads, rates, **types)
    cut = weights.size
    want_w, want_b = keras_steps(name, params, start[:cut].reshape(shape), start[cut:], grads, rates)
    for got, want, before in ((end[:cut], want_w.ravel(), start[:cut]), (end[cut:], want_b, start[cut:])):
        update = np.abs(want - before).max()
        assert np.abs(got - want).max() <= TIERS[tier] * update, (name, params, np.abs(got - want).max(), update)
    return start, end
