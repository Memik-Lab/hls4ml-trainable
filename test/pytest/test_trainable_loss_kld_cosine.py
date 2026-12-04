"""LOSS-KLD-COSINE: KL divergence (fused with a softmax output, or on any positive one) and cosine similarity, vs Keras.

Both are the loss of one sample as Keras defines it: ``kl_divergence`` is already a sum over the classes and
``cosine_similarity`` a scalar (minus the cosine of the angle between label and prediction), so neither is multiplied by the
number of outputs, unlike the mean-over-outputs losses.

* KL divergence: sum_i y'_i ln(y'_i / p'_i) with y' and p' clipped to [1e-7, 1] as Keras does (``autograd::fxp_ln``). On any
  output the gradient is -y'_i / p'_i for the predictions inside the clip. On a softmax output it is fused with the softmax,
  like the cross-entropy: the gradient is written for the logits, p_j S - y'_j with S the sum of the labels (the softmax
  needs no backward step of its own), and the softmax layer is an identity for the backward walk.
* Cosine similarity: -(y . p) / (max(|y|, 1e-7) max(|p|, 1e-7)) with its gradient (a zero prediction has a gradient that
  saturates, as Keras' is 1e7 times the normalized label).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.validate import validate_model

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
KERAS = {'kl_divergence': keras.losses.kl_divergence, 'cosine_similarity': keras.losses.cosine_similarity}
# (header, kernel function) of each variant
KERNELS = {
    'kl_divergence': ('kldivergence', 'kl_divergence'),
    'kl_divergence_softmax': ('kldivergence', 'kl_divergence_softmax'),
    'cosine_similarity': ('cosine_similarity', 'cosine_similarity'),
}


def _keras_loss_and_gradient(name, truth, pred):
    """The oracle: Keras' loss and its gradient with respect to the prediction (the input of the loss)."""
    import tensorflow as tf

    pred = tf.constant(pred[None, :], dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(pred)
        loss = KERAS[name](tf.constant(truth[None, :], dtype=tf.float64), pred)
    return float(loss[0]), tape.gradient(loss, pred).numpy()[0]


def _keras_softmax_loss_and_gradient(truth, logits):
    """Keras' KL divergence of softmax(logits): its loss, its gradient with respect to the logits and the probabilities."""
    import tensorflow as tf

    z = tf.constant(logits[None, :], dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(z)
        probabilities = tf.nn.softmax(z)
        loss = keras.losses.kl_divergence(tf.constant(truth[None, :], dtype=tf.float64), probabilities)
    return float(loss[0]), tape.gradient(loss, z).numpy()[0], probabilities.numpy()[0]


def _run_kernel(tmp_path, variant, pred, truth, pred_t=WIDE, grad_t=WIDE, loss_t=WIDE):
    header, function = KERNELS[variant]
    n_out = len(pred)
    values = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "losses/{header}.h"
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
    losses::{function}<cfg>(p, t, loss, g);
    for (int i = 0; i < {n_out}; i++) printf("%.12f %.12f %.12f\\n", (double)p[i], (double)t[i], (double)g[i]);
    printf("%.12f\\n", (double)loss);
}}
"""
    lines = run_cpp(tmp_path, src).splitlines()
    rows = np.array([[float(v) for v in line.split()] for line in lines[:n_out]])
    return rows[:, 0], rows[:, 1], rows[:, 2], float(lines[n_out])


# ---- KL divergence on any positive output ----


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_kld_wide_types_match_keras(tmp_path, seed):
    rng = np.random.default_rng(seed)
    pred = rng.uniform(0.05, 0.95, 5)
    truth = rng.dirichlet(np.ones(5))
    truth[seed] = 0.0  # a label of exactly 0 is clipped to 1e-7
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, 'kl_divergence', pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient('kl_divergence', truth_q, pred_q)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-8)
    np.testing.assert_allclose(grad, want_grad, rtol=1e-6, atol=1e-8)


def test_kld_a_prediction_outside_the_clip_has_no_gradient_like_in_keras(tmp_path):
    pred, truth = np.array([1.5, 0.0, 0.5, 0.25]), np.array([0.25, 0.25, 0.25, 0.25])
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, 'kl_divergence', pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient('kl_divergence', truth_q, pred_q)
    assert want_grad[0] == 0.0 and want_grad[1] == 0.0  # the oracle: above 1 and below 1e-7 the clip stops the gradient
    np.testing.assert_allclose(grad, want_grad, rtol=1e-6, atol=1e-8)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-8)


def test_kld_narrow_types_match_keras_up_to_their_quantum(tmp_path):
    rng = np.random.default_rng(3)
    pred, truth = rng.uniform(0.1, 0.9, 5), rng.dirichlet(np.ones(5))
    pred_q, truth_q, grad, loss = _run_kernel(
        tmp_path,
        'kl_divergence',
        pred,
        truth,
        pred_t='ap_fixed<16,2,AP_RND,AP_SAT>',
        grad_t='ap_fixed<20,6,AP_RND,AP_SAT>',
        loss_t='ap_fixed<24,10,AP_RND,AP_SAT>',
    )
    want_loss, want_grad = _keras_loss_and_gradient('kl_divergence', truth_q, pred_q)
    np.testing.assert_allclose(grad, want_grad, atol=2**-13)
    assert abs(loss - want_loss) <= 8 * 2**-14


# ---- KL divergence fused with the softmax ----


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_kld_fused_gradient_is_p_times_the_label_mass_minus_the_label(tmp_path, seed):
    rng = np.random.default_rng(10 + seed)
    logits = rng.uniform(-3, 3, 5)
    truth = rng.dirichlet(np.ones(5)) * (1.0 if seed < 2 else 0.8)  # labels that do not sum to 1 too
    want_loss, want_grad, probabilities = _keras_softmax_loss_and_gradient(truth, logits)
    _, truth_q, grad, loss = _run_kernel(tmp_path, 'kl_divergence_softmax', probabilities, truth)
    np.testing.assert_allclose(grad, want_grad, atol=1e-8)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-8)


def test_kld_fused_with_one_hot_labels_is_the_cross_entropy_gradient(tmp_path):
    logits = np.array([0.3, -1.2, 2.0, 0.5])
    truth = np.eye(4)[2]
    _, _, probabilities = _keras_softmax_loss_and_gradient(truth, logits)
    _, _, grad, _ = _run_kernel(tmp_path, 'kl_divergence_softmax', probabilities, truth)
    # the labels are clipped at 1e-7 like Keras does, so the zeros of the one-hot label weigh 1e-7 each: 3e-7 of
    # difference at most
    np.testing.assert_allclose(grad, probabilities - truth, atol=5e-7)


# ---- cosine similarity ----


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_cosine_wide_types_match_keras(tmp_path, seed):
    rng = np.random.default_rng(20 + seed)
    pred, truth = rng.uniform(-2, 2, 5), rng.uniform(-2, 2, 5)
    pred_q, truth_q, grad, loss = _run_kernel(tmp_path, 'cosine_similarity', pred, truth)
    want_loss, want_grad = _keras_loss_and_gradient('cosine_similarity', truth_q, pred_q)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-8)
    np.testing.assert_allclose(grad, want_grad, rtol=1e-6, atol=1e-8)


def test_cosine_does_not_depend_on_the_scale_of_the_prediction_and_the_gradient_is_orthogonal_to_it(tmp_path):
    truth = np.array([1.0, -0.5, 0.25])
    pred = np.array([0.5, 0.25, -1.0])
    _, _, grad, loss = _run_kernel(tmp_path, 'cosine_similarity', pred, truth)
    _, _, grad_big, loss_big = _run_kernel(tmp_path, 'cosine_similarity', 4 * pred, truth)
    assert loss_big == pytest.approx(loss, abs=1e-9)
    np.testing.assert_allclose(grad_big * 4, grad, atol=1e-9)  # the gradient scales as 1 / |p|
    assert abs(float(grad @ pred)) < 1e-9


def test_cosine_of_parallel_and_orthogonal_vectors(tmp_path):
    _, _, grad, loss = _run_kernel(tmp_path, 'cosine_similarity', np.array([2.0, 4.0]), np.array([1.0, 2.0]))
    assert loss == pytest.approx(-1.0, abs=1e-8)
    np.testing.assert_allclose(grad, [0.0, 0.0], atol=1e-8)
    _, _, _, loss = _run_kernel(tmp_path, 'cosine_similarity', np.array([1.0, 0.0]), np.array([0.0, 3.0]))
    assert loss == pytest.approx(0.0, abs=1e-9)


def test_cosine_narrow_types_match_keras_up_to_their_quantum(tmp_path):
    rng = np.random.default_rng(4)
    pred, truth = rng.uniform(-2, 2, 5), rng.uniform(-2, 2, 5)
    pred_q, truth_q, grad, loss = _run_kernel(
        tmp_path,
        'cosine_similarity',
        pred,
        truth,
        pred_t='ap_fixed<16,4,AP_RND,AP_SAT>',
        grad_t='ap_fixed<20,6,AP_RND,AP_SAT>',
        loss_t='ap_fixed<24,10,AP_RND,AP_SAT>',
    )
    want_loss, want_grad = _keras_loss_and_gradient('cosine_similarity', truth_q, pred_q)
    np.testing.assert_allclose(grad, want_grad, atol=2**-13)
    assert abs(loss - want_loss) <= 2 * 2**-14


# ---- the wiring ----


@pytest.mark.parametrize(
    'alias, name',
    [
        ('kl_divergence', 'kl_divergence'),
        ('kld', 'kl_divergence'),
        ('kullback_leibler_divergence', 'kl_divergence'),
        ('cosine_similarity', 'cosine_similarity'),
    ],
)
def test_the_names_of_the_two_losses_are_known(alias, name):
    assert tcfg.normalize_loss(alias) == name
    assert name in tcfg.IMPLEMENTED_LOSSES


def _regression():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Dense(3, name='out')(keras.layers.Dense(3, activation='relu', name='hid')(inp)))


def _classifier():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(hidden)))


def _softmax_table(config):
    config['LayerName']['logits']['Precision'] = {'result': 'fixed<18,4,RND,SAT>'}
    config['LayerName']['probs']['table_size'] = 16384


def _endpoint(tmp_path, model, loss, edit=None):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss=loss, batch_size=2)
    if edit:
        edit(config)
    hls_model = convert(model, config, tmp_path / 'prj')
    return hls_model, validate_model(hls_model, tcfg.parse_training_config(hls_model.config.config['HLSConfig']))


def test_kld_on_a_softmax_output_is_fused_and_on_another_output_it_is_not(tmp_path):
    _, fused = _endpoint(tmp_path / 'a', _classifier(), 'kl_divergence', _softmax_table)
    assert (fused.layer.name, fused.fused_softmax, fused.target.name) == ('probs', True, 'logits')
    _, plain = _endpoint(tmp_path / 'b', _regression(), 'kl_divergence')
    assert (plain.layer.name, plain.fused_softmax, plain.target.name) == ('out', False, 'out')


@pytest.mark.parametrize(
    'model, loss, edit, call',
    [
        (
            _classifier,
            'kl_divergence',
            _softmax_table,
            'losses::kl_divergence_softmax<loss_config>(layer5_out, truth, loss, grad_logits);',
        ),
        (_regression, 'kl_divergence', None, 'losses::kl_divergence<loss_config>('),
        (_regression, 'cosine_similarity', None, 'losses::cosine_similarity<loss_config>('),
    ],
)
def test_the_writer_calls_the_variant_that_fits_the_output(tmp_path, model, loss, edit, call):
    hls_model, _ = _endpoint(tmp_path, model(), loss, edit)
    hls_model.write()
    firmware = tmp_path / 'prj' / 'firmware'
    top = (firmware / 'training' / 'trainable_top.h').read_text()
    assert call in top
    assert '#include "losses/' in top


def test_cosine_on_a_softmax_output_is_refused(tmp_path):
    with pytest.raises(tcfg.ConfigError, match='softmax'):
        _endpoint(tmp_path, _classifier(), 'cosine_similarity', _softmax_table)


def test_a_softmax_network_trains_on_kl_divergence_like_keras(tmp_path):
    keras.utils.set_random_seed(31)
    model = _classifier()
    rng = np.random.default_rng(32)
    x = np.round(rng.uniform(-1, 1, (16, 4)) * 64) / 64
    y = np.round(rng.dirichlet(np.ones(3) * 0.5, 16) * 128) / 128  # soft labels on a grid
    bench = Bench(
        tmp_path,
        model,
        x,
        y,
        {'name': 'SGD', 'learning_rate': 2**-5},
        loss='kl_divergence',
        batch_size=4,
        edit=_softmax_table,
    )
    result = bench.check('kld', tier='table', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['tensors']['logits/kernel']['update'] > 1e-3


def test_a_network_trains_on_cosine_similarity_like_keras(tmp_path):
    keras.utils.set_random_seed(33)
    model = _regression()
    # a prediction that is exactly zero has a gradient of 1e7 times the label in Keras (and saturates the gradient type of
    # the firmware): the bias keeps it away from there
    model.get_layer('out').set_weights([model.get_layer('out').get_weights()[0], np.array([0.5, -0.25, 0.75])])
    rng = np.random.default_rng(34)
    x = np.round(rng.uniform(-1, 1, (16, 4)) * 64) / 64
    y = np.round(rng.uniform(-1, 1, (16, 3)) * 64) / 64
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, loss='cosine_similarity', batch_size=4)
    result = bench.check('cosine', tier='wide', epochs=3, seed=3)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
