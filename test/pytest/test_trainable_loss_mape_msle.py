"""LOSS-MAPE-MSLE: mean absolute percentage error and mean squared logarithmic error, as sums over the outputs, vs Keras.

Both are n_out times Keras' loss (sums, like the MSE kernel), with the gradient with respect to the
prediction. MAPE divides by max(|y|, 1e-7), as Keras does: a label of 0 makes the gradient 1e9 in Keras and saturates the
gradient type of the firmware (the sign is right, and nothing wraps). MSLE takes the logarithm of 1 + max(value, 1e-7), as
Keras does, with ``autograd::fxp_ln`` (UTIL-LN); below 1e-7 the prediction has no gradient (the gradient of Keras' maximum).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.validate import validate_model

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
# name -> (Keras function, kernel header, kernel function)
LOSSES = {
    'mape': keras.losses.mean_absolute_percentage_error,
    'msle': keras.losses.mean_squared_logarithmic_error,
}


def _keras_loss_and_gradient(name, truth, pred):
    """The oracle: n_out times Keras' loss and its gradient with respect to the prediction."""
    import tensorflow as tf

    n_out = pred.shape[-1]
    pred = tf.constant(pred[None, :], dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(pred)
        loss = n_out * LOSSES[name](tf.constant(truth[None, :], dtype=tf.float64), pred)
    return float(loss[0]), tape.gradient(loss, pred).numpy()[0]


def _run_kernel(tmp_path, name, pred, truth, pred_t=WIDE, grad_t=WIDE, loss_t=WIDE):
    n_out = len(pred)
    values = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "losses/{name}.h"
struct cfg {{
    static const unsigned n_out = {n_out};
    typedef {pred_t} pred_t;
    typedef {pred_t} truth_t;
    typedef {grad_t} grad_t;
    typedef {loss_t} loss_t;
}};
int main() {{
    double p_in[{n_out}] = {{{values(pred)}}};
    double t_in[{n_out}] = {{{values(truth)}}};
    cfg::pred_t p[{n_out}];
    cfg::truth_t t[{n_out}];
    cfg::grad_t g[{n_out}];
    cfg::loss_t loss;
    for (int i = 0; i < {n_out}; i++) {{ p[i] = p_in[i]; t[i] = t_in[i]; }}
    losses::{name}<cfg>(p, t, loss, g);
    for (int i = 0; i < {n_out}; i++) printf("%.12f %.12f %.12f\\n", (double)p[i], (double)t[i], (double)g[i]);
    printf("%.12f\\n", (double)loss);
}}
"""
    lines = run_cpp(tmp_path, src).splitlines()
    rows = np.array([[float(v) for v in line.split()] for line in lines[:n_out]])
    return rows[:, 0], rows[:, 1], rows[:, 2], float(lines[n_out])


def _signed_away_from_zero(rng, size, low=0.25, high=2.0):
    return rng.choice([-1.0, 1.0], size) * rng.uniform(low, high, size)


# ---- MAPE ----


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_mape_wide_types_match_keras(tmp_path, seed):
    rng = np.random.default_rng(seed)
    pred, truth = rng.uniform(-2, 2, 5), _signed_away_from_zero(rng, 5)
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, 'mape', pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient('mape', truth_q, pred_q)
    assert loss == pytest.approx(want_loss, rel=1e-6)
    np.testing.assert_allclose(grad, want_grad, rtol=1e-6)


def test_mape_an_exact_prediction_has_no_gradient(tmp_path):
    pred, truth = np.array([0.5, -1.25, 2.0]), np.array([0.5, -1.0, 2.0])
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, 'mape', pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient('mape', truth_q, pred_q)
    assert want_grad[0] == 0.0 and want_grad[2] == 0.0
    np.testing.assert_allclose(grad, want_grad, rtol=1e-6)
    assert loss == pytest.approx(want_loss, rel=1e-6)


def test_mape_a_label_of_zero_saturates_the_gradient_with_the_right_sign(tmp_path):
    # Keras divides by max(|y|, 1e-7): the gradient is +-1e9 there. grad_t holds [-2^15, 2^15 - 2^-16] and loss_t the same
    pred, truth = np.array([0.5, -0.5, 1.0]), np.array([0.0, 0.0, 1.0])
    _, _, grad, loss = _run_kernel(tmp_path, 'mape', pred, truth, grad_t='ap_fixed<32,16,AP_RND,AP_SAT>')
    want_loss, want_grad = _keras_loss_and_gradient('mape', truth, pred)
    assert want_grad[0] > 1e8 and want_grad[1] < -1e8  # the oracle
    np.testing.assert_allclose(grad, [2**15 - 2**-16, -(2**15), 0.0])
    assert loss == pytest.approx(2**15 - 2**-16) and want_loss > 1e8  # saturated, not wrapped


def test_mape_the_denominator_is_floored_at_1e_7_whatever_the_loss_type(tmp_path):
    # 1e-7 is zero in the 14 fractional bits of these types: the division is done in a wider type, so it is never by zero
    _, _, grad, loss = _run_kernel(
        tmp_path,
        'mape',
        np.array([0.5, 0.25]),
        np.array([0.0, 1.0]),
        grad_t='ap_fixed<24,10,AP_RND,AP_SAT>',
        loss_t='ap_fixed<24,10,AP_RND,AP_SAT>',
    )
    np.testing.assert_allclose(grad, [2**9 - 2**-14, -100.0], atol=1e-3)
    assert np.isfinite(loss)


def test_mape_narrow_types_match_keras_up_to_their_quantum(tmp_path):
    rng = np.random.default_rng(4)
    pred, truth = rng.uniform(-2, 2, 4), _signed_away_from_zero(rng, 4, low=0.5)
    pred_q, truth_q, grad, loss = _run_kernel(
        tmp_path,
        'mape',
        pred,
        truth,
        pred_t='ap_fixed<12,4,AP_RND,AP_SAT>',
        grad_t='ap_fixed<24,10,AP_RND,AP_SAT>',
        loss_t='ap_fixed<32,12,AP_RND,AP_SAT>',
    )
    want_loss, want_grad = _keras_loss_and_gradient('mape', truth_q, pred_q)
    np.testing.assert_allclose(grad, want_grad, atol=2**-14)
    assert abs(loss - want_loss) <= 4 * 2**-20 * 100 / 0.5


# ---- MSLE ----


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_msle_wide_types_match_keras(tmp_path, seed):
    rng = np.random.default_rng(seed)
    pred, truth = rng.uniform(0, 3, 5), rng.uniform(0, 3, 5)
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, 'msle', pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient('msle', truth_q, pred_q)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-9)
    np.testing.assert_allclose(grad, want_grad, rtol=1e-6, atol=1e-9)


def test_msle_a_negative_prediction_has_no_gradient_and_a_negative_label_is_clipped_like_keras(tmp_path):
    pred, truth = np.array([-0.5, 1.5, 0.75, 2.0]), np.array([1.0, -2.0, 0.5, 2.0])
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, 'msle', pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient('msle', truth_q, pred_q)
    assert want_grad[0] == 0.0 and want_grad[3] == 0.0  # clipped below, exact above
    np.testing.assert_allclose(grad, want_grad, rtol=1e-6, atol=1e-9)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-9)


def test_msle_narrow_types_match_keras_up_to_their_quantum(tmp_path):
    rng = np.random.default_rng(5)
    pred, truth = rng.uniform(0, 3, 6), rng.uniform(0, 3, 6)
    pred_q, truth_q, grad, loss = _run_kernel(
        tmp_path,
        'msle',
        pred,
        truth,
        pred_t='ap_fixed<14,4,AP_RND,AP_SAT>',
        grad_t='ap_fixed<20,6,AP_RND,AP_SAT>',
        loss_t='ap_fixed<24,10,AP_RND,AP_SAT>',
    )
    want_loss, want_grad = _keras_loss_and_gradient('msle', truth_q, pred_q)
    np.testing.assert_allclose(grad, want_grad, atol=3 * 2**-14)
    assert abs(loss - want_loss) <= 8 * 2**-14


# ---- the wiring ----


@pytest.mark.parametrize(
    'alias, name',
    [
        ('mape', 'mape'),
        ('mean_absolute_percentage_error', 'mape'),
        ('msle', 'msle'),
        ('mean_squared_logarithmic_error', 'msle'),
    ],
)
def test_the_two_keras_names_of_each_loss_are_known(alias, name):
    assert tcfg.normalize_loss(alias) == name
    assert name in tcfg.IMPLEMENTED_LOSSES


def _model(out=2):
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Dense(out, name='out')(keras.layers.Dense(3, activation='relu', name='hid')(inp)))


@pytest.mark.parametrize('name', ['mape', 'msle'])
def test_the_writer_calls_the_kernel_and_defines_the_loss(tmp_path, name):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss=name, batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    endpoint = validate_model(hls_model, tcfg.parse_training_config(hls_model.config.config['HLSConfig']))
    assert (endpoint.layer.name, endpoint.loss, endpoint.fused_softmax) == ('out', name, False)
    hls_model.write()
    firmware = tmp_path / 'prj' / 'firmware'
    top = (firmware / 'training' / 'trainable_top.h').read_text()
    assert f'#include "losses/{name}.h"' in top and f'losses::{name}<loss_config>(' in top
    assert f'#define TRAIN_LOSS_{name.upper()}' in (firmware / 'training' / 'trainable_defines.h').read_text()


@pytest.mark.parametrize('name', ['mape', 'msle'])
def test_the_loss_on_a_softmax_output_is_refused(tmp_path, name):
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(inp)))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss=name, batch_size=2)
    config['LayerName']['logits']['Precision'] = {'result': 'fixed<18,4,RND,SAT>'}
    hls_model = convert(model, config, tmp_path / 'prj')
    with pytest.raises(tcfg.ConfigError, match='softmax'):
        validate_model(hls_model, tcfg.parse_training_config(hls_model.config.config['HLSConfig']))


def test_a_network_trains_on_mape_like_keras(tmp_path):
    keras.utils.set_random_seed(21)
    model = _model()
    rng = np.random.default_rng(22)
    x = np.round(rng.uniform(-1, 1, (16, 4)) * 64) / 64
    y = np.round(_signed_away_from_zero(rng, 32, low=0.5, high=1.5).reshape(16, 2) * 64) / 64
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-12}, loss='mape', batch_size=4)
    result = bench.check('mape', tier='wide', epochs=3, seed=3)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-4


def test_a_network_trains_on_msle_like_keras(tmp_path):
    keras.utils.set_random_seed(23)
    model = _model()
    model.get_layer('out').set_weights(
        [np.random.default_rng(24).uniform(-0.2, 0.2, (3, 2)), np.array([1.0, 1.5])]
    )  # predictions > 0
    rng = np.random.default_rng(25)
    x = np.round(rng.uniform(-1, 1, (16, 4)) * 64) / 64
    y = np.round(rng.uniform(0.2, 3.0, (16, 2)) * 64) / 64
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-4}, loss='msle', batch_size=4)
    result = bench.check('msle', tier='wide', epochs=3, seed=3)
    assert result['passed'], result['tensors']
    assert result['tensors']['out/bias']['update'] > 1e-3
