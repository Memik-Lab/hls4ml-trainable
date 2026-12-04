"""LOSS-CCE: categorical cross-entropy fused with the softmax of the last layer (gradient p - y), against Keras."""

import keras
import numpy as np
import pytest
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
# the log is the 3-term series of autograd::fxp_log_pos (3e-2 in UTIL-FXP, worst at powers of two): per unit of label mass
LOSS_TOLERANCE = 0.03


def _keras_loss_and_gradient(truth, logits):
    """The oracle: Keras' categorical cross-entropy of softmax(logits) and its gradient with respect to the logits."""
    import tensorflow as tf

    z = tf.constant(logits[None, :], dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(z)
        probabilities = keras.layers.Softmax(dtype='float64')(z)
        loss = keras.losses.categorical_crossentropy(tf.constant(truth[None, :], dtype=tf.float64), probabilities)
    return float(loss[0]), tape.gradient(loss, z).numpy()[0], probabilities.numpy()[0]


def _run_kernel(tmp_path, probabilities, truth, pred_t=WIDE, grad_t=WIDE, loss_t=WIDE):
    n_out = len(probabilities)
    values = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "losses/categorical_crossentropy.h"
struct cfg {{
    static const unsigned n_out = {n_out};
    typedef {pred_t} pred_t;
    typedef {pred_t} truth_t;
    typedef {grad_t} grad_t;
    typedef {loss_t} loss_t;
}};
int main() {{
    double p_in[{n_out}] = {{{values(probabilities)}}};
    double y_in[{n_out}] = {{{values(truth)}}};
    cfg::pred_t p[{n_out}];
    cfg::truth_t y[{n_out}];
    cfg::grad_t g[{n_out}];
    cfg::loss_t loss;
    for (int i = 0; i < {n_out}; i++) {{ p[i] = p_in[i]; y[i] = y_in[i]; }}
    losses::categorical_crossentropy<cfg>(p, y, loss, g);
    for (int i = 0; i < {n_out}; i++) printf("%.12f ", (double)g[i]);
    printf("\\n%.12f\\n", (double)loss);
}}
"""
    lines = run_cpp(tmp_path, src).splitlines()
    return np.array(lines[0].split(), dtype=float), float(lines[1])


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_the_gradient_is_the_probabilities_minus_the_labels(tmp_path, seed):
    rng = np.random.default_rng(seed)
    logits = rng.uniform(-3, 3, 5)
    truth = np.eye(5)[seed] if seed % 2 == 0 else rng.dirichlet(np.ones(5))  # one-hot and soft labels
    _, want_grad, probabilities = _keras_loss_and_gradient(truth, logits)
    grad, _ = _run_kernel(tmp_path, probabilities, truth)
    np.testing.assert_allclose(grad, want_grad, atol=1e-8)


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_the_loss_follows_keras_within_the_documented_tolerance(tmp_path, seed):
    rng = np.random.default_rng(10 + seed)
    logits = rng.uniform(-3, 3, 6)
    truth = np.eye(6)[seed] if seed % 2 == 0 else rng.dirichlet(np.ones(6))
    want_loss, _, probabilities = _keras_loss_and_gradient(truth, logits)
    _, loss = _run_kernel(tmp_path, probabilities, truth)
    assert loss == pytest.approx(want_loss, abs=LOSS_TOLERANCE)


def test_a_zero_probability_is_clipped_like_keras_does(tmp_path):
    # the true class has probability 0: Keras clips at 1e-7 (loss 16.118); the gradient is still p - y = -1
    grad, loss = _run_kernel(tmp_path, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(grad, [-1.0, 1.0, 0.0], atol=1e-12)
    assert loss == pytest.approx(-np.log(1e-7), abs=0.1)


def test_a_narrow_gradient_type_rounds_the_difference_once(tmp_path):
    probabilities, truth = np.array([0.7, 0.2, 0.1]), np.array([1.0, 0.0, 0.0])
    grad, _ = _run_kernel(tmp_path, probabilities, truth, grad_t='ap_fixed<8,2,AP_RND,AP_SAT>')
    np.testing.assert_allclose(grad, probabilities - truth, atol=2**-7)
    np.testing.assert_allclose(grad * 64, np.round(grad * 64), atol=1e-9)  # on the grid of 6 fractional bits


def _classifier():
    inp = keras.Input((4,), name='x')
    logits = keras.layers.Dense(3, name='logits')(inp)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(logits))


def test_the_writer_feeds_the_loss_the_probabilities_and_the_logits_layer_its_gradient(tmp_path):
    from trainable_utils import fake_dense_kind  # noqa: F401  (a stand-in kind for Dense and Softmax, no kernels needed here)

    from hls4ml.trainable import kinds

    saved = list(kinds.KINDS)

    class Stand(kinds.BackwardKind):
        name = 'stand_in'
        classes = ('Dense', 'Softmax')

        def backward_call(self, layer, context):
            return [f'// {layer.name}']

    kinds.register(Stand)
    try:
        model = _classifier()
        config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='categorical_crossentropy', batch_size=2)
        config['LayerName']['logits']['Precision'] = {'grad': 'fixed<24,8>', 'result': 'fixed<18,4,RND,SAT>'}
        convert(model, config, tmp_path / 'prj').write()
    finally:
        kinds.KINDS[:] = saved
    firmware = tmp_path / 'prj' / 'firmware'
    top = (firmware / 'training' / 'trainable_top.h').read_text()
    assert 'losses::categorical_crossentropy<loss_config>(layer3_out, truth, loss, grad_logits);' in top
    src = """
#include <cstdio>
#include <type_traits>
#include "training/trainable_top.h"
int main() {
    printf("%d\\n", (int)std::is_same<loss_config::pred_t, result_t>::value);
    printf("%d %d\\n", (int)loss_config::grad_t::width, (int)loss_config::grad_t::iwidth);
}
"""
    assert run_cpp(tmp_path, src, flags=['-I', str(firmware)]).splitlines() == ['1', '24 8']
