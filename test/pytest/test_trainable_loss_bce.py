"""LOSS-BCE: binary cross-entropy (plain and focal, on a sigmoid output or from logits), against Keras.

As a sum over the outputs, like the MSE kernel (n_out times Keras' mean over the last axis). Four kernels, in
losses/binary_crossentropy.h:

* ``binary_crossentropy``: the model's output is a sigmoid, fused with the loss like the softmax with the cross-entropy: the
  loss reads the probabilities p (what the forward sigmoid computed) and writes the gradient for the layer that feeds the
  sigmoid, p - y; the sigmoid layer is an identity for the backward walk. The value is
  -(y ln p' + (1 - y) ln(1 - p')) with p'
  clipped to [1e-7, 1 - 1e-7] as Keras does (``autograd::fxp_ln``); the gradient is the exact derivative, p - y, also where
  Keras' clip would stop it (Keras recovers the logits of a sigmoid output and has p - y there too).
* ``binary_focal_crossentropy`` at Keras' defaults (gamma 2, no class balancing): (1 - p_t)^2 times the cross-entropy, with
  p_t = y p + (1 - y)(1 - p); fused with the sigmoid, the gradient for its input is
  (1 - p_t)^2 (p - y) - 2 (1 - p_t) (2y - 1) p (1 - p) bce, with no division.
* ``binary_crossentropy_from_logits`` and ``binary_focal_crossentropy_from_logits``: the output of the model is the logits z,
  the loss takes the sigmoid itself (``autograd::fxp_sigmoid``) and the stable value
  max(z, 0) - z y + ln(1 + e^-|z|), and writes
  the gradient with respect to z (sigmoid(z) - y for the plain one).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.validate import validate_model

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
# kernel -> (Keras loss, from logits)
KERNELS = {
    'binary_crossentropy': (keras.losses.binary_crossentropy, False),
    'binary_focal_crossentropy': (keras.losses.binary_focal_crossentropy, False),
    'binary_crossentropy_from_logits': (keras.losses.binary_crossentropy, True),
    'binary_focal_crossentropy_from_logits': (keras.losses.binary_focal_crossentropy, True),
}


def _keras_loss_and_gradient(kernel, truth, logits):
    """The oracle: n_out times Keras' loss, its gradient with respect to the logits z, and sigmoid(z)."""
    import tensorflow as tf

    function, from_logits = KERNELS[kernel]
    z = tf.constant(logits[None, :], dtype=tf.float64)
    n_out = logits.shape[-1]
    with tf.GradientTape() as tape:
        tape.watch(z)
        probabilities = tf.nn.sigmoid(z)
        loss_input = z if from_logits else probabilities
        loss = n_out * function(tf.constant(truth[None, :], dtype=tf.float64), loss_input, from_logits=from_logits)
    return float(loss[0]), tape.gradient(loss, z).numpy()[0], probabilities.numpy()[0]


def _run_kernel(tmp_path, kernel, values, truth, pred_t=WIDE, grad_t=WIDE, loss_t=WIDE):
    """``values`` are what the loss reads: the probabilities (fused sigmoid) or the logits (from logits)."""
    n_out = len(values)
    listing = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "losses/binary_crossentropy.h"
struct cfg {{
    static const unsigned n_out = {n_out};
    static const unsigned n_truth = {n_out};
    typedef {pred_t} pred_t;
    typedef {pred_t} truth_t;
    typedef {grad_t} grad_t;
    typedef {loss_t} loss_t;
}};
int main() {{
    double p_in[{n_out}] = {{{listing(values)}}};
    double y_in[{n_out}] = {{{listing(truth)}}};
    cfg::pred_t p[{n_out}];
    cfg::truth_t y[{n_out}];
    cfg::grad_t g[{n_out}];
    cfg::loss_t loss;
    for (int i = 0; i < {n_out}; i++) {{ p[i] = p_in[i]; y[i] = y_in[i]; }}
    losses::{kernel}<cfg>(p, y, loss, g);
    for (int i = 0; i < {n_out}; i++) printf("%.12f %.12f %.12f\\n", (double)p[i], (double)y[i], (double)g[i]);
    printf("%.12f\\n", (double)loss);
}}
"""
    lines = run_cpp(tmp_path, src).splitlines()
    rows = np.array([[float(v) for v in line.split()] for line in lines[:n_out]])
    return rows[:, 0], rows[:, 1], rows[:, 2], float(lines[n_out])


def _given(kernel, logits, probabilities):
    return logits if KERNELS[kernel][1] else probabilities


@pytest.mark.parametrize('kernel', KERNELS)
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_wide_types_match_keras(tmp_path, kernel, seed):
    rng = np.random.default_rng(seed)
    logits = rng.uniform(-5, 5, 6)
    truth = np.round(rng.uniform(0, 1, 6), 3) if seed == 2 else (rng.uniform(size=6) < 0.5).astype(float)  # hard and soft
    _, _, probabilities = _keras_loss_and_gradient(kernel, truth, logits)
    got_in, truth_q, grad, loss = _run_kernel(tmp_path, kernel, _given(kernel, logits, probabilities), truth)
    # the oracle is evaluated at the values the firmware held (quantization of the inputs)
    logits_q = got_in if KERNELS[kernel][1] else np.log(got_in / (1 - got_in))
    want_loss, want_grad, _ = _keras_loss_and_gradient(kernel, truth_q, logits_q)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-8)
    np.testing.assert_allclose(grad, want_grad, atol=1e-7)


def test_the_plain_gradient_is_p_minus_y_on_a_sigmoid_output_and_sigmoid_of_z_minus_y_from_logits(tmp_path):
    z = np.array([-3.0, -0.5, 0.0, 1.25, 4.0])
    y = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    p = 1 / (1 + np.exp(-z))
    _, _, grad, _ = _run_kernel(tmp_path, 'binary_crossentropy', p, y)
    np.testing.assert_allclose(grad, p - y, atol=1e-9)
    _, _, grad, _ = _run_kernel(tmp_path, 'binary_crossentropy_from_logits', z, y)
    np.testing.assert_allclose(grad, p - y, atol=1e-8)


def test_a_probability_of_zero_is_clipped_for_the_value_like_keras_but_not_for_the_gradient(tmp_path):
    _, _, grad, loss = _run_kernel(tmp_path, 'binary_crossentropy', np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    assert loss == pytest.approx(2 * -np.log(1e-7), rel=1e-6)  # Keras: 16.118 per output (value only)
    np.testing.assert_allclose(grad, [-1.0, 1.0], atol=1e-12)  # the exact derivative p - y: what Keras has from the logits


def test_from_logits_is_stable_for_large_logits(tmp_path):
    z, y = np.array([40.0, -40.0, 40.0, -40.0]), np.array([0.0, 1.0, 1.0, 0.0])
    _, _, grad, loss = _run_kernel(tmp_path, 'binary_crossentropy_from_logits', z, y)
    assert loss == pytest.approx(80.0, abs=1e-6)  # 40 + 40 + e^-40 + e^-40
    np.testing.assert_allclose(grad, [1.0, -1.0, 0.0, 0.0], atol=1e-9)


@pytest.mark.parametrize('kernel', ['binary_focal_crossentropy', 'binary_focal_crossentropy_from_logits'])
def test_focal_down_weights_the_easy_example(tmp_path, kernel):
    # y = 1: a confident right prediction (z = 4) against an uncertain one (z = 0): the factor is (1 - p)^2
    z = np.array([4.0, 0.0])
    p = 1 / (1 + np.exp(-z))
    _, _, _, loss = _run_kernel(tmp_path, kernel, _given(kernel, z, p), np.array([1.0, 1.0]))
    want = (1 - p) ** 2 * -np.log(p)
    assert loss == pytest.approx(float(want.sum()), rel=1e-6)


@pytest.mark.parametrize('kernel', KERNELS)
def test_narrow_types_match_keras_up_to_their_quantum(tmp_path, kernel):
    rng = np.random.default_rng(7)
    logits = rng.uniform(-3, 3, 5)
    truth = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    _, _, probabilities = _keras_loss_and_gradient(kernel, truth, logits)
    got_in, truth_q, grad, loss = _run_kernel(
        tmp_path,
        kernel,
        _given(kernel, logits, probabilities),
        truth,
        pred_t='ap_fixed<20,5,AP_RND,AP_SAT>',
        grad_t='ap_fixed<20,6,AP_RND,AP_SAT>',
        loss_t='ap_fixed<24,10,AP_RND,AP_SAT>',
    )
    logits_q = got_in if KERNELS[kernel][1] else np.log(got_in / (1 - got_in))
    want_loss, want_grad, _ = _keras_loss_and_gradient(kernel, truth_q, logits_q)
    np.testing.assert_allclose(grad, want_grad, atol=2**-13)
    assert abs(loss - want_loss) <= 6 * 2**-14


# ---- the wiring ----


def _binary(output='sigmoid', n_out=2):
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    out = keras.layers.Dense(n_out, name='logits')(hidden)
    return keras.Model(inp, keras.layers.Activation('sigmoid', name='prob')(out) if output == 'sigmoid' else out)


def _classifier():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(inp)))


def _table(config):
    config['LayerName']['prob']['table_size'] = 16384
    config['LayerName']['prob']['Precision']['table'] = 'fixed<32,8,RND,SAT>'


def _endpoint(tmp_path, model, loss, edit=None):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss=loss, batch_size=2)
    if edit:
        edit(config)
    hls_model = convert(model, config, tmp_path / 'prj')
    return hls_model, validate_model(hls_model, tcfg.parse_training_config(hls_model.config.config['HLSConfig']))


@pytest.mark.parametrize(
    'loss',
    [
        'binary_crossentropy',
        'binary_focal_crossentropy',
        'binary_crossentropy_from_logits',
        'binary_focal_crossentropy_from_logits',
    ],
)
def test_the_names_are_implemented(loss):
    assert tcfg.normalize_loss(loss) == loss
    assert loss in tcfg.IMPLEMENTED_LOSSES


@pytest.mark.parametrize('loss', ['binary_crossentropy', 'binary_focal_crossentropy'])
def test_a_sigmoid_output_is_fused_with_the_loss(tmp_path, loss):
    _, endpoint = _endpoint(tmp_path, _binary(), loss, _table)
    assert (endpoint.layer.name, endpoint.fused_sigmoid, endpoint.fused_softmax, endpoint.target.name) == (
        'prob',
        True,
        False,
        'logits',
    )


@pytest.mark.parametrize('loss', ['binary_crossentropy_from_logits', 'binary_focal_crossentropy_from_logits'])
def test_from_logits_reads_the_output_layer_and_is_not_fused(tmp_path, loss):
    _, endpoint = _endpoint(tmp_path, _binary(output='linear'), loss)
    assert (endpoint.layer.name, endpoint.fused_sigmoid, endpoint.target.name) == ('logits', False, 'logits')


@pytest.mark.parametrize('loss', ['binary_crossentropy', 'binary_focal_crossentropy'])
def test_the_sigmoid_loss_needs_a_sigmoid_output(tmp_path, loss):
    with pytest.raises(tcfg.ConfigError, match='sigmoid'):
        _endpoint(tmp_path, _binary(output='linear'), loss)


@pytest.mark.parametrize('loss', ['binary_crossentropy_from_logits', 'binary_focal_crossentropy_from_logits'])
def test_from_logits_on_a_sigmoid_or_softmax_output_is_refused(tmp_path, loss):
    with pytest.raises(tcfg.ConfigError, match='sigmoid'):
        _endpoint(tmp_path / 'a', _binary(), loss, _table)
    with pytest.raises(tcfg.ConfigError, match='softmax'):
        _endpoint(
            tmp_path / 'b',
            _classifier(),
            loss,
            lambda c: c['LayerName']['logits'].update(Precision={'result': 'fixed<18,4,RND,SAT>'}),
        )


def test_a_loss_on_probabilities_is_refused_on_a_sigmoid_that_is_not_fused_with_it_the_others_keep_the_sigmoid_kernel(
    tmp_path,
):
    # mse on a sigmoid output: the sigmoid is a step of the backward (SIGMOID-BWD), not an identity
    from hls4ml.trainable.backward import plan_backward

    hls_model, _ = _endpoint(tmp_path / 'mse', _binary(), 'mse', _table)
    assert ('prob', 'sigmoid') in [(step.layer.name, step.kind.name) for step in plan_backward(hls_model)]
    hls_model, _ = _endpoint(tmp_path / 'bce', _binary(), 'binary_crossentropy', _table)
    assert 'prob' not in [step.layer.name for step in plan_backward(hls_model)]  # fused: no step for the sigmoid


@pytest.mark.parametrize(
    'loss, output, call',
    [
        (
            'binary_crossentropy',
            'sigmoid',
            'losses::binary_crossentropy<loss_config>(layer5_out, truth, loss, grad_logits);',
        ),
        (
            'binary_focal_crossentropy',
            'sigmoid',
            'losses::binary_focal_crossentropy<loss_config>(layer5_out, truth, loss, grad_logits);',
        ),
        ('binary_crossentropy_from_logits', 'linear', 'losses::binary_crossentropy_from_logits<loss_config>('),
        ('binary_focal_crossentropy_from_logits', 'linear', 'losses::binary_focal_crossentropy_from_logits<loss_config>('),
    ],
)
def test_the_writer_calls_the_kernel_that_fits_the_output(tmp_path, loss, output, call):
    hls_model, _ = _endpoint(tmp_path, _binary(output=output), loss, _table if output == 'sigmoid' else None)
    hls_model.write()
    top = (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert call in top and '#include "losses/binary_crossentropy.h"' in top


@pytest.mark.parametrize(
    'loss',
    [
        keras.losses.BinaryFocalCrossentropy(gamma=1.0),
        keras.losses.BinaryFocalCrossentropy(apply_class_balancing=True),
        keras.losses.BinaryFocalCrossentropy(label_smoothing=0.1),
        keras.losses.BinaryCrossentropy(label_smoothing=0.1),
    ],
)
def test_parameters_other_than_keras_defaults_are_refused(loss):
    model = _binary()
    model.compile(optimizer='sgd', loss=loss)
    with pytest.raises(tcfg.ConfigError, match='default'):
        tcfg.config_from_keras_model(model, optimizer='SGD', batch_size=2)


@pytest.mark.parametrize(
    'loss, name',
    [
        (keras.losses.BinaryCrossentropy(), 'binary_crossentropy'),
        (keras.losses.BinaryCrossentropy(from_logits=True), 'binary_crossentropy_from_logits'),
        (keras.losses.BinaryFocalCrossentropy(), 'binary_focal_crossentropy'),
        (keras.losses.BinaryFocalCrossentropy(from_logits=True), 'binary_focal_crossentropy_from_logits'),
    ],
)
def test_the_loss_object_is_read_back_with_its_from_logits(loss, name):
    model = _binary()
    model.compile(optimizer='sgd', loss=loss)
    assert tcfg.config_from_keras_model(model, optimizer='SGD', batch_size=2)['Model']['Losses'] == [name]


# ---- networks ----


def _data(n_out, soft=False, seed=51):
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(-1, 1, (16, 4)) * 64) / 64
    teacher = rng.uniform(-1.5, 1.5, (4, n_out))
    p = 1 / (1 + np.exp(-(x @ teacher)))
    return x, np.round(p * 64) / 64 if soft else (p > 0.5).astype(float)


@pytest.mark.parametrize('loss', ['binary_crossentropy', 'binary_focal_crossentropy'])
@pytest.mark.parametrize('n_out', [1, 2])
def test_a_network_with_a_sigmoid_output_trains_like_keras(tmp_path, loss, n_out):
    keras.utils.set_random_seed(52)
    x, y = _data(n_out, soft=loss == 'binary_focal_crossentropy')
    bench = Bench(
        tmp_path, _binary(n_out=n_out), x, y, {'name': 'SGD', 'learning_rate': 2**-3}, loss=loss, batch_size=4, edit=_table
    )
    result = bench.check(loss, tier='table', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['tensors']['logits/kernel']['update'] > 1e-3


@pytest.mark.parametrize('loss', ['binary_crossentropy_from_logits', 'binary_focal_crossentropy_from_logits'])
def test_a_network_that_outputs_logits_trains_like_keras_at_the_wide_tier(tmp_path, loss):
    keras.utils.set_random_seed(53)
    x, y = _data(2)
    bench = Bench(tmp_path, _binary(output='linear'), x, y, {'name': 'SGD', 'learning_rate': 2**-3}, loss=loss, batch_size=4)
    result = bench.check(loss, tier='narrow', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['tensors']['logits/kernel']['update'] > 1e-3
