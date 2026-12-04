"""LN-BWD-P: backward through LayerNormalization and the update of its scale and bias (io_parallel), against Keras.

The kernel recomputes the normalized input and 1/sqrt(var + epsilon) of the sample from the saved input with the code of the
forward (bit for bit the values of the forward pass), then
``dL/dx = r (g - mean(g) - xh mean(g xh))`` with ``g = dL/dy * scale`` per token, and the scale and bias gradients are the
sums of ``dL/dy * xh`` and ``dL/dy`` over the tokens and the batch.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward
from hls4ml.trainable.optimizer_types import derive_scalar_type

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
LR = 0.0625


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_batches(tokens, features, epsilon, gamma, beta, batches, trained=True):
    """The oracle: Keras' LayerNormalization in double precision, backward with gradient g, SGD on the batch mean."""
    import tensorflow as tf

    layer = keras.layers.LayerNormalization(epsilon=epsilon, dtype='float64')
    layer.build((None, tokens, features))
    layer.set_weights([gamma, beta])
    optimizer = keras.optimizers.SGD(learning_rate=LR)
    dx_all = []
    for x, g in batches:
        x_t = tf.constant(x.reshape(-1, tokens, features))
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_t)
            y = layer(x_t)
        g_t = tf.constant(g.reshape(-1, tokens, features))
        dx_all.append(tape.gradient(y, x_t, output_gradients=g_t).numpy().reshape(len(x), -1))
        if trained:
            dg, db = tape.gradient(y, [layer.gamma, layer.beta], output_gradients=g_t)
            optimizer.apply_gradients([(dg / len(x), layer.gamma), (db / len(x), layer.beta)])
    return np.concatenate(dx_all), np.array(layer.gamma), np.array(layer.beta)


def _run(tmp_path, tokens, features, epsilon, gamma, beta, batches, needs_input_grad=True, trained=True):
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    n = tokens * features
    gx_arg, print_gx = (
        ('gx', f'for (int i = 0; i < {n}; i++) printf("%.12f ", (double)gx[i]); printf("\\n");')
        if needs_input_grad
        else ('(char *)0', '')
    )
    calls = []
    for x, g in batches:
        for s in range(size):
            update = 'true' if s == size - 1 else 'false'
            calls.append(
                f'    {{ double x_in[{n}] = {{{_values(x[s])}}}; double g_in[{n}] = {{{_values(g[s])}}};\n'
                f'      for (int i = 0; i < {n}; i++) {{ x[i] = x_in[i]; gy[i] = g_in[i]; }}\n'
                f'      nnet::layernormalization_backpass<cfg>(gy, {gx_arg}, x, scale, bias, {update}, hyper);\n'
                f'      {print_gx} }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/layernorm_backprop.h"
typedef {scalar.cpp} opt_scalar_t;
struct cfg : nnet::layernormalization_config {{
    static const unsigned seq_len = {tokens};
    static const unsigned n_in = {features};
    static constexpr double epsilon = {epsilon!r};
    typedef {WIDE} scale_t; typedef {WIDE} bias_t; typedef {WIDE} accum_t; typedef {WIDE} xhat_t; typedef {WIDE} inv_t;
    static const int n_weights = {features};
    static const int n_bias = {features};
    static const int n_rows = {features};
    static const bool trained = {str(trained).lower()};
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {WIDE} grad_t;
    {f'typedef {WIDE} in_grad_t;' if needs_input_grad else ''}
    typedef {WIDE} grad_accum_t; typedef {WIDE} opt_m_t; typedef {WIDE} opt_v_t;
    typedef autograd::Sgd rule_t;
}};
int main() {{
    double s_in[{features}] = {{{_values(gamma)}}};
    double b_in[{features}] = {{{_values(beta)}}};
    cfg::scale_t scale[{features}];
    cfg::bias_t bias[{features}];
    for (int i = 0; i < {features}; i++) {{ scale[i] = s_in[i]; bias[i] = b_in[i]; }}
    ap_fixed<24, 10> x[{n}];
    cfg::grad_t gy[{n}];
    {'cfg::in_grad_t gx[%d];' % n if needs_input_grad else ''}
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {LR!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int i = 0; i < {features}; i++) printf("%.12f ", (double)scale[i]);
    printf("\\n");
    for (int i = 0; i < {features}; i++) printf("%.12f ", (double)bias[i]);
    printf("\\n");
}}
"""
    lines = [np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, source).splitlines()]
    return (np.array(lines[:-2]) if needs_input_grad else None), lines[-2], lines[-1]


def _data(seed, tokens, features, n_batches, size):
    rng = np.random.default_rng(seed)
    gamma, beta = rng.uniform(0.5, 1.5, features), rng.uniform(-0.5, 0.5, features)
    batches = [
        (
            np.round(rng.uniform(-3, 3, (size, tokens * features)) * 1024) / 1024,
            rng.uniform(-1, 1, (size, tokens * features)),
        )
        for _ in range(n_batches)
    ]
    return gamma, beta, batches


@pytest.mark.parametrize('tokens,features,epsilon', [(6, 8, 1e-3), (4, 6, 1e-5), (5, 5, 2e-3), (1, 16, 1e-3), (3, 3, 1e-6)])
def test_one_batch_matches_keras(tmp_path, tokens, features, epsilon):
    gamma, beta, batches = _data(tokens, tokens, features, 1, 4)
    dx, s, b = _run(tmp_path, tokens, features, epsilon, gamma, beta, batches)
    want_dx, want_s, want_b = _keras_batches(tokens, features, epsilon, gamma, beta, batches)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(s, want_s, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_three_batches_use_the_updated_parameters(tmp_path):
    gamma, beta, batches = _data(1, 4, 8, 3, 2)
    dx, s, b = _run(tmp_path, 4, 8, 1e-3, gamma, beta, batches)
    want_dx, want_s, want_b = _keras_batches(4, 8, 1e-3, gamma, beta, batches)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(s, want_s, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_without_an_input_gradient_the_parameters_are_still_trained_and_a_frozen_layer_is_not(tmp_path):
    gamma, beta, batches = _data(2, 4, 8, 1, 2)
    _, s, b = _run(tmp_path, 4, 8, 1e-3, gamma, beta, batches, needs_input_grad=False)
    _, want_s, want_b = _keras_batches(4, 8, 1e-3, gamma, beta, batches)
    np.testing.assert_allclose(s, want_s, atol=1e-6)
    dx, s, b = _run(tmp_path, 4, 8, 1e-3, gamma, beta, batches, trained=False)
    want_dx, _, _ = _keras_batches(4, 8, 1e-3, gamma, beta, batches, trained=False)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(s, gamma, atol=1e-9)
    np.testing.assert_allclose(b, beta, atol=1e-9)


def _model(epsilon=1e-3, **kwargs):
    inp = keras.Input((6, 8), name='x')
    h = keras.layers.Dense(8, name='first')(inp)
    h = keras.layers.LayerNormalization(epsilon=epsilon, name='ln', **kwargs)(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def test_layer_normalization_is_in_the_plan(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'),
        ('ln', 'layernorm'),
        ('first', 'conv1d'),
    ]


def _train(tmp_path, model, io_type='io_parallel', optimizer=None):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 8)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 8, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, optimizer or {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type=io_type)
    result = bench.check('ln', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    return result


@pytest.mark.parametrize(
    'kwargs', [dict(), dict(epsilon=1e-5), dict(epsilon=2e-3)], ids=['default', 'epsilon_1e-5', 'epsilon_2e-3']
)
def test_a_network_with_layer_normalization_trains_like_keras(tmp_path, kwargs):
    result = _train(tmp_path, _model(**kwargs))
    assert {'ln/kernel', 'ln/bias', 'first/kernel', 'out/kernel'} <= set(result['tensors'])
    assert result['tensors']['ln/kernel']['update'] > 1e-3


@pytest.mark.parametrize('kwargs', [dict(scale=False), dict(center=False), dict(rms_scaling=True)])
def test_a_normalization_the_firmware_cannot_train_as_keras_does_is_refused(kwargs):
    # without gamma or beta hls4ml makes constants of ones or zeros that the firmware would train and Keras has not; hls4ml's
    # converter ignores rms_scaling
    with pytest.raises(tcfg.ConfigError, match=next(iter(kwargs))):
        tcfg.config_from_keras_model(_model(**kwargs), optimizer='SGD', loss='mse', batch_size=2)


def test_the_scale_and_the_bias_of_the_normalization_are_trained(tmp_path):
    result = _train(tmp_path, _model(), optimizer={'name': 'Adam', 'learning_rate': 2**-9})
    assert result['tensors']['ln/kernel']['update'] > 0 and result['tensors']['ln/bias']['update'] > 0
