"""LOSS-MSE: the mean-squared-error kernel (a sum over the outputs, with its gradient) and its config, against Keras."""

import keras
import numpy as np
import pytest
from trainable_utils import compiler, convert, fake_dense_kind, run_cpp  # noqa: F401

from hls4ml.trainable import config as tcfg

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _keras_loss_and_gradient(truth, pred):
    """The oracle: n_out times Keras' mse (the firmware keeps the sum over the outputs) and its gradient wrt the input."""
    import tensorflow as tf

    n_out = pred.shape[-1]
    pred = tf.constant(pred[None, :], dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(pred)
        loss = n_out * keras.losses.mean_squared_error(tf.constant(truth[None, :], dtype=tf.float64), pred)
    return float(loss[0]), tape.gradient(loss, pred).numpy()[0]


def _run_kernel(tmp_path, pred, truth, pred_t=WIDE, grad_t=WIDE, loss_t=WIDE):
    """Run losses::mse on a sample; return what the firmware held as inputs, its loss and its gradient."""
    n_out = len(pred)
    values = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "losses/mse.h"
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
    losses::mse<cfg>(p, t, loss, g);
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
    np.testing.assert_allclose(grad, want_grad, rtol=1e-6, atol=1e-8)


def test_narrow_types_match_keras_up_to_their_quantum(tmp_path):
    rng = np.random.default_rng(3)
    pred, truth = rng.uniform(-2, 2, 6), rng.uniform(-2, 2, 6)
    pred_q, truth_q, grad, loss = _run_kernel(
        tmp_path,
        pred,
        truth,
        pred_t='ap_fixed<12,4,AP_RND,AP_SAT>',
        grad_t='ap_fixed<16,6,AP_RND,AP_SAT>',
        loss_t='ap_fixed<24,10,AP_RND,AP_SAT>',
    )
    want_loss, want_grad = _keras_loss_and_gradient(truth_q, pred_q)
    # the inputs have 8 fractional bits, so the difference and its double are exact in 10: only the loss is rounded, per term
    np.testing.assert_allclose(grad, want_grad, atol=1e-9)
    assert abs(loss - want_loss) <= 6 * 2**-15


def test_a_large_error_saturates_the_gradient(tmp_path):
    # grad_t is ap_fixed<8,3> (range [-4, 4), step 2^-5): -2 * (truth - pred) = -7 and 7 must clip, not wrap
    pred, truth = np.array([-3.5, 3.5, 0.25]), np.array([0.0, 0.0, 0.0])
    _, _, grad, loss = _run_kernel(tmp_path, pred, truth, grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(grad, [-4.0, 4.0 - 2**-5, 0.5], atol=1e-12)
    assert loss == pytest.approx(3.5**2 + 3.5**2 + 0.25**2, rel=1e-6)


def _write(tmp_path, edit=None):
    inp = keras.Input((4,), name='x')
    out = keras.layers.Dense(2, name='out')(keras.layers.Dense(3, activation='relu', name='hid')(inp))
    model = keras.Model(inp, out)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    if edit:
        edit(config)
    convert(model, config, tmp_path / 'prj').write()
    return tmp_path / 'prj' / 'firmware'


@pytest.mark.usefixtures('fake_dense_kind')
def test_the_writer_describes_the_loss_of_the_output_layer(tmp_path):
    def edit(config):
        config['LayerName']['out']['Precision'] = {'grad': 'fixed<24,8>', 'grad_accum': 'fixed<40,12>'}

    firmware = _write(tmp_path, edit)
    src = """
#include <cstdio>
#include <type_traits>
#include "training/trainable_parameters.h"
int main() {
    printf("%d\\n", (int)loss_config::n_out);
    printf("%d\\n", (int)std::is_same<loss_config::pred_t, result_t>::value);
    printf("%d %d\\n", (int)loss_config::grad_t::width, (int)loss_config::grad_t::iwidth);
    printf("%d\\n", (int)loss_config::loss_t::width);
}
"""
    assert run_cpp(tmp_path, src, flags=['-I', str(firmware)]).splitlines() == ['2', '1', '24 8', '40']
