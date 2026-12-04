"""LOSS-MAE: mean absolute error as a sum over the outputs, with its gradient, and its wiring, against Keras.

The firmware loss is n_out times Keras' ``mae`` (sums, like the MSE kernel), and its gradient with
respect to the prediction is -sign(y - p), which is 0 where the prediction is exact (the gradient of ``abs`` in Keras).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.validate import validate_model

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _keras_loss_and_gradient(truth, pred):
    """The oracle: n_out times Keras' mean_absolute_error and its gradient with respect to the prediction."""
    import tensorflow as tf

    n_out = pred.shape[-1]
    pred = tf.constant(pred[None, :], dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(pred)
        loss = n_out * keras.losses.mean_absolute_error(tf.constant(truth[None, :], dtype=tf.float64), pred)
    return float(loss[0]), tape.gradient(loss, pred).numpy()[0]


def _run_kernel(tmp_path, pred, truth, pred_t=WIDE, grad_t=WIDE, loss_t=WIDE):
    """Run losses::mae on a sample; return what the firmware held as inputs, its loss and its gradient."""
    n_out = len(pred)
    values = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "losses/mae.h"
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
    losses::mae<cfg>(p, t, loss, g);
    for (int i = 0; i < {n_out}; i++) printf("%.12f %.12f %.12f\\n", (double)p[i], (double)t[i], (double)g[i]);
    printf("%.12f\\n", (double)loss);
}}
"""
    lines = run_cpp(tmp_path, src).splitlines()
    rows = np.array([[float(v) for v in line.split()] for line in lines[:n_out]])
    return rows[:, 0], rows[:, 1], rows[:, 2], float(lines[n_out])


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_wide_types_match_keras(tmp_path, seed):
    rng = np.random.default_rng(seed)
    pred, truth = rng.uniform(-2, 2, 5), rng.uniform(-2, 2, 5)
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient(truth_q, pred_q)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-8)
    np.testing.assert_allclose(grad, want_grad, atol=1e-12)


def test_an_exact_prediction_has_no_gradient_like_in_keras(tmp_path):
    pred, truth = np.array([0.5, -1.25, 2.0, 0.75]), np.array([0.5, -1.0, 2.0, 0.5])
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient(truth_q, pred_q)
    np.testing.assert_allclose(want_grad, [0.0, -1.0, 0.0, 1.0])  # the oracle itself: sign(p - y), 0 at a tie
    np.testing.assert_allclose(grad, want_grad, atol=1e-12)
    assert loss == pytest.approx(want_loss, abs=1e-9)


def test_narrow_types_match_keras_up_to_their_quantum(tmp_path):
    rng = np.random.default_rng(3)
    pred, truth = rng.uniform(-2, 2, 6), rng.uniform(-2, 2, 6)
    pred_q, truth_q, grad, loss = _run_kernel(
        tmp_path,
        pred,
        truth,
        pred_t='ap_fixed<12,4,AP_RND,AP_SAT>',
        grad_t='ap_fixed<8,2,AP_RND,AP_SAT>',
        loss_t='ap_fixed<24,10,AP_RND,AP_SAT>',
    )
    want_loss, want_grad = _keras_loss_and_gradient(truth_q, pred_q)
    np.testing.assert_allclose(grad, want_grad, atol=1e-12)  # +-1 and 0 are exact in any type with an integer bit
    assert loss == pytest.approx(want_loss, abs=1e-9)  # the differences are exact in the inputs' 8 fractional bits


def test_a_gradient_type_with_no_room_for_one_saturates_just_below_it(tmp_path):
    # ap_fixed<8,1> holds [-1, 1 - 2^-7]: the gradient +1 clips, -1 is exact
    _, _, grad, _ = _run_kernel(
        tmp_path, np.array([2.0, -2.0, 0.0]), np.array([0.0, 0.0, 0.0]), grad_t='ap_fixed<8,1,AP_RND,AP_SAT>'
    )
    np.testing.assert_allclose(grad, [1.0 - 2**-7, -1.0, 0.0], atol=1e-12)


def test_the_loss_does_not_wrap_in_a_narrow_accumulator(tmp_path):
    # four errors of 3.5 in a type that holds [-8, 8): the sum 14 clips, it must not wrap to a negative number
    pred, truth = np.array([3.5, 3.5, 3.5, 3.5]), np.zeros(4)
    _, _, _, loss = _run_kernel(tmp_path, pred, truth, loss_t='ap_fixed<16,4,AP_RND,AP_SAT>')
    assert loss == pytest.approx(8.0 - 2**-12)


def _model(activation=None, out=2):
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(out, activation=activation, name='out')(hidden))


@pytest.mark.parametrize('name', ['mae', 'mean_absolute_error'])
def test_mae_is_a_known_loss_under_both_keras_names(name):
    assert tcfg.normalize_loss(name) == 'mae'
    assert 'mae' in tcfg.IMPLEMENTED_LOSSES


def test_a_compiled_model_with_the_mae_loss_object_is_read_back_as_mae():
    model = _model()
    model.compile(optimizer='sgd', loss=keras.losses.MeanAbsoluteError())
    config = tcfg.config_from_keras_model(model, optimizer='SGD', batch_size=2)
    assert config['Model']['Losses'] == ['mae']


def test_the_writer_calls_the_kernel_and_defines_the_loss(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mae', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    endpoint = validate_model(hls_model, tcfg.parse_training_config(hls_model.config.config['HLSConfig']))
    assert (endpoint.layer.name, endpoint.loss, endpoint.fused_softmax, endpoint.size) == ('out', 'mae', False, 2)
    hls_model.write()
    firmware = tmp_path / 'prj' / 'firmware'
    top = (firmware / 'training' / 'trainable_top.h').read_text()
    assert '#include "losses/mae.h"' in top
    assert 'losses::mae<loss_config>(' in top
    assert '#define TRAIN_LOSS_MAE' in (firmware / 'training' / 'trainable_defines.h').read_text()
    assert (firmware / 'losses' / 'mae.h').exists()


def test_mae_on_a_softmax_output_is_refused(tmp_path):
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(inp)))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mae', batch_size=2)
    config['LayerName']['logits']['Precision'] = {'result': 'fixed<18,4,RND,SAT>'}
    hls_model = convert(model, config, tmp_path / 'prj')
    with pytest.raises(tcfg.ConfigError, match='softmax'):
        validate_model(hls_model, tcfg.parse_training_config(hls_model.config.config['HLSConfig']))


@pytest.mark.parametrize(
    'optimizer', [{'name': 'SGD', 'learning_rate': 2**-5}, {'name': 'SGD', 'momentum': 0.5, 'learning_rate': 2**-5}]
)
def test_a_network_trains_like_keras(tmp_path, optimizer):
    keras.utils.set_random_seed(11)
    model = _model()
    rng = np.random.default_rng(12)
    x = np.round(rng.uniform(-1, 1, (16, 4)) * 64) / 64
    y = np.round(np.tanh(x @ rng.uniform(-1, 1, (4, 2))) * 64) / 64
    bench = Bench(tmp_path, model, x, y, optimizer, loss='mae', batch_size=4)
    result = bench.check('mae', tier='wide', epochs=3, seed=2)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
    out, directory = bench.run('loss', epochs=3, seed=2)
    losses = [float(line.split()[3]) for line in out.splitlines() if line.startswith('epoch')]
    assert losses[-1] < losses[0]
