"""BN-BWD-P: BatchNormalization in inference mode: the gradient passes, scale and bias are trained, statistics are not."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_references import fold_batch_normalization
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward
from hls4ml.trainable.optimizer_types import derive_scalar_type
from hls4ml.utils.config import config_from_keras_model

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
LR = 0.0625


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_batches(n_channels, n_pixels, scale, bias, batches, trained=True):
    """The oracle: y = scale * x + bias per channel in Keras (a folded batch-normalization layer), backward with upstream
    gradient g, then keras.optimizers.SGD on the batch mean."""
    import tensorflow as tf

    s = keras.Variable(scale, dtype='float64')
    b = keras.Variable(bias, dtype='float64')
    optimizer = keras.optimizers.SGD(learning_rate=LR)
    dx_all = []
    for x, g in batches:
        x_t = tf.constant(x.reshape(len(x), n_pixels, n_channels))
        g_t = tf.constant(g.reshape(len(x), n_pixels, n_channels))
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_t)
            y = x_t * tf.convert_to_tensor(s) + tf.convert_to_tensor(b)
        dx_all.append(tape.gradient(y, x_t, output_gradients=g_t).numpy().reshape(len(x), -1))
        if trained:
            ds, db = tape.gradient(y, [s, b], output_gradients=g_t)
            optimizer.apply_gradients([(ds / len(x), s), (db / len(x), b)])
    return np.concatenate(dx_all), np.array(s), np.array(b)


def _run(
    tmp_path, n_channels, n_pixels, scale, bias, batches, needs_input_grad=True, trained=True, per_channel_filters=True
):
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    n = n_channels * n_pixels
    n_filt = n_channels if per_channel_filters else -1  # hls4ml: n_filt is -1 for a normalization after a Dense layer
    in_grad = f'typedef {WIDE} in_grad_t;' if needs_input_grad else ''
    gx_arg = 'gx' if needs_input_grad else '(char *)0'
    print_gx = f'for (int i = 0; i < {n}; i++) printf("%.12f ", (double)gx[i]); printf("\\n");' if needs_input_grad else ''
    calls = []
    for x, g in batches:
        for s in range(size):
            update = 'true' if s == size - 1 else 'false'
            calls.append(
                f'    {{ double x_in[{n}] = {{{_values(x[s])}}}; double g_in[{n}] = {{{_values(g[s])}}};\n'
                f'      for (int i = 0; i < {n}; i++) {{ x[i] = x_in[i]; gy[i] = g_in[i]; }}\n'
                f'      nnet::batchnorm_backpass<cfg>(gy, {gx_arg}, x, scale, bias, {update}, hyper);\n      {print_gx} }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/batchnorm_backprop.h"
typedef {scalar.cpp} opt_scalar_t;
struct cfg {{
    static const unsigned n_in = {n};
    static const int n_filt = {n_filt};
    static const unsigned n_scale_bias = {n_channels};
    static const int n_weights = {n_channels};
    static const int n_bias = {n_channels};
    static const int n_rows = {n_channels};
    static const bool trained = {str(trained).lower()};
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {WIDE} scale_t;
    typedef {WIDE} bias_t;
    typedef {WIDE} grad_t;
    {in_grad}
    typedef {WIDE} grad_accum_t;
    typedef {WIDE} opt_m_t;
    typedef {WIDE} opt_v_t;
    typedef autograd::Sgd rule_t;
}};
int main() {{
    double s_in[{n_channels}] = {{{_values(scale)}}};
    double b_in[{n_channels}] = {{{_values(bias)}}};
    cfg::scale_t scale[{n_channels}];
    cfg::bias_t bias[{n_channels}];
    for (int c = 0; c < {n_channels}; c++) {{ scale[c] = s_in[c]; bias[c] = b_in[c]; }}
    ap_fixed<24, 12> x[{n}];
    cfg::grad_t gy[{n}];
    {'cfg::in_grad_t gx[%d];' % n if needs_input_grad else ''}
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {LR!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int c = 0; c < {n_channels}; c++) printf("%.12f ", (double)scale[c]);
    printf("\\n");
    for (int c = 0; c < {n_channels}; c++) printf("%.12f ", (double)bias[c]);
    printf("\\n");
}}
"""
    lines = [np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, source).splitlines()]
    return (np.array(lines[:-2]) if needs_input_grad else None), lines[-2], lines[-1]


def _data(seed, n_channels, n_pixels, n_batches, size):
    rng = np.random.default_rng(seed)
    n = n_channels * n_pixels
    scale, bias = rng.uniform(0.5, 1.5, n_channels), rng.uniform(-0.5, 0.5, n_channels)
    batches = [
        (np.round(rng.uniform(-2, 2, (size, n)) * 1024) / 1024, rng.uniform(-1, 1, (size, n))) for _ in range(n_batches)
    ]
    return scale, bias, batches


@pytest.mark.parametrize(
    'n_channels,n_pixels', [(3, 16), (4, 1), (1, 9), (5, 4)], ids=['3x16', 'dense_4', 'single_channel', '5x4']
)
def test_scale_and_bias_train_like_keras_and_the_gradient_is_scaled(tmp_path, n_channels, n_pixels):
    scale, bias, batches = _data(n_channels, n_channels, n_pixels, 2, 4)
    dx, s, b = _run(tmp_path, n_channels, n_pixels, scale, bias, batches, per_channel_filters=n_pixels > 1)
    want_dx, want_s, want_b = _keras_batches(n_channels, n_pixels, scale, bias, batches)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(s, want_s, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_without_an_input_gradient_and_when_frozen(tmp_path):
    scale, bias, batches = _data(1, 3, 4, 1, 2)
    _, s, b = _run(tmp_path, 3, 4, scale, bias, batches, needs_input_grad=False)
    _, want_s, want_b = _keras_batches(3, 4, scale, bias, batches)
    np.testing.assert_allclose(s, want_s, atol=1e-6)
    dx, s, b = _run(tmp_path, 3, 4, scale, bias, batches, trained=False)
    want_dx, _, _ = _keras_batches(3, 4, scale, bias, batches, trained=False)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(s, scale, atol=1e-9)
    np.testing.assert_allclose(b, bias, atol=1e-9)


def _cnn():
    inp = keras.Input((6, 6, 2), name='x')
    h = keras.layers.Conv2D(3, 3, name='conv')(inp)
    h = keras.layers.BatchNormalization(name='bn')(h)
    h = keras.layers.Activation('relu', name='act')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def test_the_batch_normalization_node_is_kept_in_a_trainable_model(tmp_path):
    model = _cnn()
    fold_batch_normalization(model)
    plain_config = config_from_keras_model(model, granularity='name')
    plain_names = [layer.name for layer in convert(model, plain_config, tmp_path / 'plain').get_layers()]
    assert 'bn' not in plain_names  # upstream folds it into the convolution
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'trainable')
    assert 'bn' in [layer.name for layer in hls_model.get_layers()]
    plan = plan_backward(hls_model)
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('act', 'relu'), ('bn', 'batchnorm'), ('conv', 'conv2d')
    ]  # fmt: skip


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    model = _cnn()
    reference = fold_batch_normalization(model, seed=1)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 2, 2)) * 0.2))
    return Bench(
        tmp_path_factory.mktemp('bn'), model, x, y, {'name': 'SGD', 'learning_rate': 0.03}, batch_size=4, reference=reference
    )


def test_a_cnn_with_batch_normalization_trains_like_the_folded_keras_model(bench):
    result = bench.check('bn', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'bn/kernel', 'bn/bias', 'out/kernel'} <= set(result['tensors'])  # scale and bias are trained


def test_a_dense_network_with_batch_normalization_trains_like_the_folded_keras_model(tmp_path):
    # after a Dense layer hls4ml's n_filt is -1: one scale and one bias per element
    keras.utils.set_random_seed(1)
    inp = keras.Input((6,), name='x')
    h = keras.layers.Dense(5, name='hid')(inp)
    h = keras.layers.BatchNormalization(name='bn')(h)
    h = keras.layers.Activation('relu', name='act')(h)
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(h))
    reference = fold_batch_normalization(model, seed=2)
    rng = np.random.default_rng(1)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6, 2)) * 0.3))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 0.05}, batch_size=4, reference=reference)
    result = bench.check('dense_bn', tier='wide', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['tensors']['bn/kernel']['update'] > 1e-3  # the scale moved: it is trained
