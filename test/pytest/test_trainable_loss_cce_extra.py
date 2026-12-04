"""LOSS-CCE-EXTRA: sparse and focal categorical cross-entropy, fused with the softmax of the last layer, against Keras.

* ``sparse_categorical_crossentropy``: the label is the index of the class (one number per sample: ``n_truth`` is 1, its type
  is int, not the n_out one-hot values of the other losses). Loss -ln(p_label), gradient p - onehot(label) for the logits,
  as the cross-entropy; a label outside [0, n_out) contributes nothing (loss and gradient 0).
* ``categorical_focal_crossentropy`` at Keras' defaults (alpha 0.25, gamma 2): loss
  alpha sum_i (1 - p_i)^2 (-y_i ln p_i), with
  the probabilities clipped to [1e-7, 1 - 1e-7]. Fused with the softmax, the gradient for the logits is, with
  h_i = alpha y_i (1 - p_i) (2 p_i ln p_i - (1 - p_i)) (0 where p_i is clipped): dloss/dz_k = h_k - p_k sum_i h_i.
  Other values of alpha and gamma (and a label smoothing) are refused.
The logarithm is autograd::fxp_ln (exact to the quantum of the type it is computed in).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.validate import validate_model

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _keras_sparse(label, logits):
    """The oracle: Keras' sparse cross-entropy of softmax(logits), its gradient wrt the logits, the probabilities."""
    import tensorflow as tf

    z = tf.constant(logits[None, :], dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(z)
        probabilities = tf.nn.softmax(z)
        loss = keras.losses.sparse_categorical_crossentropy(tf.constant([label]), probabilities)
    return float(loss[0]), tape.gradient(loss, z).numpy()[0], probabilities.numpy()[0]


def _keras_focal(truth, logits):
    import tensorflow as tf

    z = tf.constant(logits[None, :], dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(z)
        probabilities = tf.nn.softmax(z)
        loss = keras.losses.categorical_focal_crossentropy(tf.constant(truth[None, :], dtype=tf.float64), probabilities)
    return float(loss[0]), tape.gradient(loss, z).numpy()[0], probabilities.numpy()[0]


def _run_kernel(tmp_path, function, probabilities, truth, truth_t, n_truth, pred_t=WIDE, grad_t=WIDE, loss_t=WIDE):
    n_out = len(probabilities)
    values = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "losses/categorical_crossentropy.h"
struct cfg {{
    static const unsigned n_out = {n_out};
    static const unsigned n_truth = {n_truth};
    typedef {pred_t} pred_t;
    typedef {truth_t} truth_t;
    typedef {grad_t} grad_t;
    typedef {loss_t} loss_t;
}};
int main() {{
    double p_in[{n_out}] = {{{values(probabilities)}}};
    double y_in[{n_truth}] = {{{values(truth)}}};
    cfg::pred_t p[{n_out}];
    cfg::truth_t y[{n_truth}];
    cfg::grad_t g[{n_out}];
    cfg::loss_t loss;
    for (int i = 0; i < {n_out}; i++) p[i] = p_in[i];
    for (int i = 0; i < {n_truth}; i++) y[i] = y_in[i];
    losses::{function}<cfg>(p, y, loss, g);
    for (int i = 0; i < {n_out}; i++) printf("%.12f ", (double)g[i]);
    printf("\\n%.12f\\n", (double)loss);
}}
"""
    lines = run_cpp(tmp_path, src).splitlines()
    return np.array(lines[0].split(), dtype=float), float(lines[1])


def _sparse(tmp_path, probabilities, label, **types):
    return _run_kernel(tmp_path, 'sparse_categorical_crossentropy', probabilities, np.array([label]), 'int', 1, **types)


def _focal(tmp_path, probabilities, truth, **types):
    return _run_kernel(tmp_path, 'categorical_focal_crossentropy', probabilities, truth, WIDE, len(truth), **types)


# ---- sparse ----


@pytest.mark.parametrize('label', [0, 2, 4])
def test_sparse_gradient_is_the_probabilities_minus_the_one_hot_label_and_the_loss_follows_keras(tmp_path, label):
    logits = np.random.default_rng(label).uniform(-3, 3, 5)
    want_loss, want_grad, probabilities = _keras_sparse(label, logits)
    grad, loss = _sparse(tmp_path, probabilities, label)
    np.testing.assert_allclose(grad, want_grad, atol=1e-8)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-8)


def test_sparse_a_zero_probability_is_clipped_like_keras_does(tmp_path):
    grad, loss = _sparse(tmp_path, np.array([0.0, 1.0, 0.0]), 0)
    np.testing.assert_allclose(grad, [-1.0, 1.0, 0.0], atol=1e-12)
    assert loss == pytest.approx(-np.log(1e-7), rel=1e-6)


@pytest.mark.parametrize('label', [-1, 3, 17])
def test_sparse_a_label_outside_the_classes_contributes_nothing(tmp_path, label):
    grad, loss = _sparse(tmp_path, np.array([0.2, 0.5, 0.3]), label)
    np.testing.assert_allclose(grad, [0.0, 0.0, 0.0], atol=1e-12)
    assert loss == 0.0


def test_sparse_a_narrow_gradient_type_rounds_the_difference_once(tmp_path):
    probabilities = np.array([0.7, 0.2, 0.1])
    grad, _ = _sparse(tmp_path, probabilities, 0, grad_t='ap_fixed<8,2,AP_RND,AP_SAT>')
    np.testing.assert_allclose(grad, probabilities - np.eye(3)[0], atol=2**-7)
    np.testing.assert_allclose(grad * 64, np.round(grad * 64), atol=1e-9)  # on the grid of 6 fractional bits


# ---- focal ----


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_focal_wide_types_match_keras(tmp_path, seed):
    rng = np.random.default_rng(seed)
    logits = rng.uniform(-3, 3, 5)
    truth = np.eye(5)[seed] if seed % 2 == 0 else rng.dirichlet(np.ones(5))  # one-hot and soft labels
    want_loss, want_grad, probabilities = _keras_focal(truth, logits)
    grad, loss = _focal(tmp_path, probabilities, truth)
    np.testing.assert_allclose(grad, want_grad, atol=1e-8)
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-8)


def test_focal_probabilities_in_the_clip_have_no_gradient_like_in_keras(tmp_path):
    logits = np.array([20.0, 0.0, 0.0])  # p = [1 - 4e-9, 2e-9, 2e-9]: all of them are clipped
    want_loss, want_grad, probabilities = _keras_focal(np.array([1.0, 0.0, 0.0]), logits)
    np.testing.assert_allclose(want_grad, 0.0, atol=1e-12)  # the oracle
    grad, loss = _focal(tmp_path, probabilities, np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(grad, 0.0, atol=1e-12)
    assert loss == pytest.approx(want_loss, abs=1e-9)


def test_focal_is_smaller_than_the_cross_entropy_where_the_prediction_is_good_and_weights_the_hard_case(tmp_path):
    # alpha (1 - p)^2 down-weights the easy example much more than the hard one: the ratio to the cross-entropy
    # is 0.25 (1 - p)^2
    for p_label, factor in ((0.9, 0.25 * 0.1**2), (0.2, 0.25 * 0.8**2)):
        probabilities = np.array([p_label, 1 - p_label])
        _, loss = _focal(tmp_path, probabilities, np.array([1.0, 0.0]))
        assert loss == pytest.approx(factor * -np.log(p_label), rel=1e-6)


def test_focal_narrow_types_match_keras_up_to_their_quantum(tmp_path):
    rng = np.random.default_rng(5)
    logits = rng.uniform(-2, 2, 4)
    truth = np.eye(4)[1]
    want_loss, want_grad, probabilities = _keras_focal(truth, logits)
    grad, loss = _focal(
        tmp_path,
        probabilities,
        truth,
        pred_t='ap_fixed<18,2,AP_RND,AP_SAT>',
        grad_t='ap_fixed<16,4,AP_RND,AP_SAT>',
        loss_t='ap_fixed<24,10,AP_RND,AP_SAT>',
    )
    np.testing.assert_allclose(
        grad, want_grad, atol=2e-3
    )  # the probabilities are held to 2^-16: a few quanta of the gradient
    assert abs(loss - want_loss) <= 1e-3


# ---- the wiring ----


def _classifier():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(5, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(hidden)))


def _regression():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Dense(3, name='out')(keras.layers.Dense(3, activation='relu', name='hid')(inp)))


def _softmax_table(config):
    config['LayerName']['logits']['Precision'] = {'result': 'fixed<18,4,RND,SAT>'}
    config['LayerName']['probs']['table_size'] = 16384


def _endpoint(tmp_path, model, loss, edit=None):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss=loss, batch_size=2)
    if edit:
        edit(config)
    hls_model = convert(model, config, tmp_path / 'prj')
    return hls_model, validate_model(hls_model, tcfg.parse_training_config(hls_model.config.config['HLSConfig']))


@pytest.mark.parametrize(
    'alias, name',
    [
        ('sparse_categorical_crossentropy', 'sparse_categorical_crossentropy'),
        ('categorical_focal_crossentropy', 'categorical_focal_crossentropy'),
    ],
)
def test_the_loss_names_are_implemented(alias, name):
    assert tcfg.normalize_loss(alias) == name
    assert name in tcfg.IMPLEMENTED_LOSSES


@pytest.mark.parametrize('loss', ['sparse_categorical_crossentropy', 'categorical_focal_crossentropy'])
def test_both_need_a_softmax_output_and_fuse_with_it(tmp_path, loss):
    _, endpoint = _endpoint(tmp_path / 'a', _classifier(), loss, _softmax_table)
    assert (endpoint.layer.name, endpoint.fused_softmax, endpoint.target.name) == ('probs', True, 'logits')
    with pytest.raises(tcfg.ConfigError, match='softmax'):
        _endpoint(tmp_path / 'b', _regression(), loss)


def test_a_sparse_model_takes_one_label_and_the_others_take_one_value_per_output(tmp_path):
    hls_model, _ = _endpoint(tmp_path / 'a', _classifier(), 'sparse_categorical_crossentropy', _softmax_table)
    hls_model.write()
    firmware = tmp_path / 'a' / 'prj' / 'firmware'
    assert '#define TRAIN_N_TRUTH 1' in (firmware / 'training' / 'trainable_defines.h').read_text()
    assert (
        'const loss_config::truth_t truth[loss_config::n_truth]' in (firmware / 'training' / 'trainable_top.h').read_text()
    )
    src = """
#include <cstdio>
#include <type_traits>
#include "training/trainable_parameters.h"
int main() {
    printf("%d %d\\n", (int)loss_config::n_out, (int)loss_config::n_truth);
    printf("%d\\n", (int)std::is_same<loss_config::truth_t, int>::value);
}
"""
    assert run_cpp(tmp_path, src, flags=['-I', str(firmware)]).split() == ['3', '1', '1']
    other, _ = _endpoint(tmp_path / 'b', _classifier(), 'categorical_focal_crossentropy', _softmax_table)
    other.write()
    assert (
        '#define TRAIN_N_TRUTH 3' in (tmp_path / 'b' / 'prj' / 'firmware' / 'training' / 'trainable_defines.h').read_text()
    )


@pytest.mark.parametrize(
    'loss, call',
    [
        (
            'sparse_categorical_crossentropy',
            'losses::sparse_categorical_crossentropy<loss_config>(layer5_out, truth, loss, grad_logits);',
        ),
        (
            'categorical_focal_crossentropy',
            'losses::categorical_focal_crossentropy<loss_config>(layer5_out, truth, loss, grad_logits);',
        ),
    ],
)
def test_the_writer_calls_the_kernel_with_the_probabilities_and_the_gradient_of_the_logits(tmp_path, loss, call):
    hls_model, _ = _endpoint(tmp_path, _classifier(), loss, _softmax_table)
    hls_model.write()
    assert call in (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_top.h').read_text()


@pytest.mark.parametrize(
    'loss',
    [
        keras.losses.CategoricalFocalCrossentropy(alpha=0.5),
        keras.losses.CategoricalFocalCrossentropy(gamma=1.0),
        keras.losses.CategoricalFocalCrossentropy(label_smoothing=0.1),
        keras.losses.CategoricalFocalCrossentropy(from_logits=True),
    ],
)
def test_focal_with_other_parameters_than_keras_defaults_is_refused(loss):
    model = _classifier()
    model.compile(optimizer='sgd', loss=loss)
    with pytest.raises(tcfg.ConfigError, match='default'):
        tcfg.config_from_keras_model(model, optimizer='SGD', batch_size=2)


def test_focal_at_keras_defaults_is_read_back_from_the_loss_object():
    model = _classifier()
    model.compile(optimizer='sgd', loss=keras.losses.CategoricalFocalCrossentropy())
    assert tcfg.config_from_keras_model(model, optimizer='SGD', batch_size=2)['Model']['Losses'] == [
        'categorical_focal_crossentropy'
    ]


# ---- networks ----


def _data(sparse):
    rng = np.random.default_rng(41)
    teacher = rng.uniform(-1, 1, (4, 3))
    x, hx = (np.round(rng.uniform(-1, 1, (n, 4)) * 64) / 64 for n in (16, 12))
    labels = lambda data: np.argmax(data @ teacher, axis=1)  # noqa: E731
    encode = (lambda data: labels(data).reshape(-1, 1).astype(float)) if sparse else (lambda data: np.eye(3)[labels(data)])
    return x, encode(x), hx, encode(hx)


@pytest.mark.parametrize('loss', ['sparse_categorical_crossentropy', 'categorical_focal_crossentropy'])
def test_a_network_trains_like_keras_and_the_bench_reports_the_held_out_accuracy_of_keras(tmp_path, loss):
    keras.utils.set_random_seed(42)
    x, y, hx, hy = _data(loss.startswith('sparse'))
    bench = Bench(
        tmp_path,
        _classifier(),
        x,
        y,
        {'name': 'SGD', 'learning_rate': 2**-4},
        loss=loss,
        batch_size=4,
        edit=_softmax_table,
        heldout=(hx, hy),
    )
    result = bench.check('train', tier='table', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['tensors']['logits/kernel']['update'] > 1e-3
    out = tmp_path / 'train'
    assert bench.heldout_lines(out)[-1][2] >= 0.0  # an accuracy is reported (-1 is "none")
    keras_loss, keras_accuracy = bench.evaluate(out / 'weights_final')
    epoch, held_loss, held_accuracy = bench.heldout_lines(out)[-1]
    assert abs(held_loss - keras_loss) < 0.05 * max(1.0, abs(keras_loss))  # the table of the softmax
    assert abs(held_accuracy - keras_accuracy) <= 1.0 / len(hx) + 1e-9  # at most one sample on a tie of the table
