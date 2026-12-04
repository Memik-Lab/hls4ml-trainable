"""DENSE-BWD-P: backward through a Dense layer (io_parallel) and its batch-end update, against Keras."""

import keras
import numpy as np
from trainable_utils import run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
N_IN, N_OUT = 5, 3


def _keras_batches(weights, bias, batches, lr, trained=True):
    """The oracle. For each batch of (x, g): Keras' own backward of a Dense layer with upstream gradient g, then
    keras.optimizers.SGD with the batch-average gradients. Returns dL/dx of every sample, the weights and the bias."""
    import tensorflow as tf

    layer = keras.layers.Dense(N_OUT, dtype='float64')  # the oracle in double precision
    layer.build((None, N_IN))
    layer.set_weights([weights, bias])
    optimizer = keras.optimizers.SGD(learning_rate=lr)
    dx_all = []
    for x, g in batches:
        x_t = tf.constant(x)
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_t)
            y = layer(x_t)
        dx_all.append(tape.gradient(y, x_t, output_gradients=tf.constant(g)).numpy())
        if trained:
            dw, db = tape.gradient(y, [layer.kernel, layer.bias], output_gradients=tf.constant(g))
            size = len(x)
            optimizer.apply_gradients([(dw / size, layer.kernel), (db / size, layer.bias)])
    return np.concatenate(dx_all), np.array(layer.kernel), np.array(layer.bias)


def _run(
    tmp_path,
    weights,
    bias,
    batches,
    lr,
    weight_t=WIDE,
    grad_t=WIDE,
    in_grad_t=WIDE,
    accum_t=WIDE,
    trained=True,
    needs_input_grad=True,
    transposed=False,
    partial=False,
):
    """Run nnet::dense_backpass sample by sample; update at the last sample of each batch (unless ``partial``).
    Returns dL/dx of every sample (or None), the weights as a (n_in, n_out) matrix and the bias at the end."""
    size = len(batches[0][0])
    log2 = int(np.log2(size))
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': lr})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    stored = weights.T if transposed else weights
    gx_arg = 'gx' if needs_input_grad else '(char *)0'
    print_gx = (
        f'for (int i = 0; i < {N_IN}; i++) printf("%.12f ", (double)gx[i]); printf("\\n");' if needs_input_grad else ''
    )
    calls = []
    for x, g in batches:
        for s in range(size):
            update = 'false' if partial else ('true' if s == size - 1 else 'false')
            calls.append(
                f'    {{ double x_in[{N_IN}] = {{{values(x[s])}}}; double g_in[{N_OUT}] = {{{values(g[s])}}};\n'
                f'      for (int i = 0; i < {N_IN}; i++) x[i] = x_in[i];\n'
                f'      for (int j = 0; j < {N_OUT}; j++) gy[j] = g_in[j];\n'
                f'      nnet::dense_backpass<cfg>(gy, {gx_arg}, x, w, b, {update}, hyper);\n'
                f'      {print_gx} }}'
            )
    in_grad_typedef = f'typedef {in_grad_t} in_grad_t;' if needs_input_grad else ''
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/dense_backprop.h"
typedef {scalar.cpp} opt_scalar_t;
struct cfg {{
    static const unsigned n_in = {N_IN};
    static const unsigned n_out = {N_OUT};
    static const bool trained = {str(trained).lower()};
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const bool weights_transposed = {str(transposed).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {log2};
    typedef {weight_t} weight_t;
    typedef {weight_t} bias_t;
    typedef {grad_t} grad_t;
    {in_grad_typedef}
    typedef {accum_t} grad_accum_t;
    typedef {accum_t} opt_m_t;
    typedef {accum_t} opt_v_t;
    typedef autograd::Sgd rule_t;
}};
int main() {{
    double w_in[{N_IN * N_OUT}] = {{{values(stored)}}};
    double b_in[{N_OUT}] = {{{values(bias)}}};
    cfg::weight_t w[{N_IN * N_OUT}];
    cfg::bias_t b[{N_OUT}];
    for (int i = 0; i < {N_IN * N_OUT}; i++) w[i] = w_in[i];
    for (int j = 0; j < {N_OUT}; j++) b[j] = b_in[j];
    ap_fixed<24, 12> x[{N_IN}];
    cfg::grad_t gy[{N_OUT}];
    {'cfg::in_grad_t gx[' + str(N_IN) + '];' if needs_input_grad else ''}
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {lr!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int i = 0; i < {N_IN * N_OUT}; i++) printf("%.12f ", (double)w[i]);
    printf("\\n");
    for (int j = 0; j < {N_OUT}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
}}
"""
    lines = [np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, src).splitlines()]
    dx = np.array(lines[:-2]) if needs_input_grad else None
    w = lines[-2].reshape(N_OUT, N_IN).T if transposed else lines[-2].reshape(N_IN, N_OUT)
    return dx, w, lines[-1]


def _data(seed, n_batches, size):
    rng = np.random.default_rng(seed)
    weights, bias = rng.uniform(-1, 1, (N_IN, N_OUT)), rng.uniform(-0.5, 0.5, N_OUT)
    # inputs are multiples of 2^-10 (the test bench's input type holds them exactly)
    batches = [
        (np.round(rng.uniform(-2, 2, (size, N_IN)) * 1024) / 1024, rng.uniform(-1, 1, (size, N_OUT)))
        for _ in range(n_batches)
    ]
    return weights, bias, batches


def test_one_batch_matches_keras(tmp_path):
    weights, bias, batches = _data(0, 1, 4)
    dx, w, b = _run(tmp_path, weights, bias, batches, 0.125)
    want_dx, want_w, want_b = _keras_batches(weights, bias, batches, 0.125)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_the_accumulators_are_cleared_after_every_update(tmp_path):
    weights, bias, batches = _data(1, 3, 2)
    dx, w, b = _run(tmp_path, weights, bias, batches, 0.0625)
    want_dx, want_w, want_b = _keras_batches(weights, bias, batches, 0.0625)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)  # later batches use the updated weights
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_nothing_changes_before_the_batch_ends(tmp_path):
    weights, bias, batches = _data(2, 1, 4)
    _, w, b = _run(tmp_path, weights, bias, batches, 0.125, partial=True)
    np.testing.assert_allclose(w, weights, atol=1e-9)
    np.testing.assert_allclose(b, bias, atol=1e-9)


def test_a_frozen_layer_passes_the_gradient_and_keeps_its_weights(tmp_path):
    weights, bias, batches = _data(3, 1, 2)
    dx, w, b = _run(tmp_path, weights, bias, batches, 0.125, trained=False)
    want_dx, _, _ = _keras_batches(weights, bias, batches, 0.125, trained=False)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, weights, atol=1e-9)
    np.testing.assert_allclose(b, bias, atol=1e-9)


def test_without_an_input_gradient_the_weights_are_still_trained(tmp_path):
    weights, bias, batches = _data(4, 1, 2)
    _, w, b = _run(tmp_path, weights, bias, batches, 0.125, needs_input_grad=False)
    _, want_w, want_b = _keras_batches(weights, bias, batches, 0.125)
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_transposed_weights_are_updated_element_for_element(tmp_path):
    weights, bias, batches = _data(5, 2, 2)
    dx, w, b = _run(tmp_path, weights, bias, batches, 0.125, transposed=True)
    want_dx, want_w, want_b = _keras_batches(weights, bias, batches, 0.125)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, want_w, atol=1e-6)  # w is un-transposed by _run
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_narrow_types_stay_close_to_keras(tmp_path):
    narrow = 'ap_fixed<16,6,AP_RND,AP_SAT>'
    weights, bias, batches = _data(6, 2, 4)
    weights, bias = np.round(weights * 1024) / 1024, np.round(bias * 1024) / 1024
    batches = [(x, np.round(g * 1024) / 1024) for x, g in batches]
    dx, w, b = _run(
        tmp_path,
        weights,
        bias,
        batches,
        0.125,
        weight_t=narrow,
        grad_t=narrow,
        in_grad_t=narrow,
        accum_t='ap_fixed<32,12,AP_RND,AP_SAT>',
    )
    want_dx, want_w, want_b = _keras_batches(weights, bias, batches, 0.125)
    # each value is rounded to 2^-10 once per step (weights: twice, in the update and in the next backward)
    assert np.abs(dx - want_dx).max() <= 2 * 2**-10 + N_OUT * 2**-10 * 2
    assert np.abs(w - want_w).max() <= 2 * 2**-10
    assert np.abs(b - want_b).max() <= 2 * 2**-10


def test_dense_layers_have_a_backward_kernel_in_the_plan(tmp_path):
    from trainable_utils import convert

    from hls4ml.trainable.backward import plan_backward

    inp = keras.Input((N_IN,), name='x')
    model = keras.Model(inp, keras.layers.Dense(N_OUT, name='out')(inp))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name, step.mode) for step in plan] == [('out', 'dense', 'kernel')]
