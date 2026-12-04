"""RELU-BWD-P: backward through ReLU (io_parallel), alone and chained with the Dense kernel, against Keras."""

import keras
import numpy as np
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
N_IN, N_OUT = 5, 3


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_relu_backward(pre, g):
    """The oracle: Keras' ReLU layer, backward with upstream gradient g."""
    import tensorflow as tf

    x = tf.constant(pre)
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = keras.layers.Activation('relu', dtype='float64')(x)
    return tape.gradient(y, x, output_gradients=tf.constant(g)).numpy()


def _run_relu(tmp_path, pre, g, grad_t=WIDE, in_grad_t=WIDE, pre_t='ap_fixed<24,10,AP_RND,AP_SAT>'):
    n = len(pre)
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/relu_backprop.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {grad_t} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
int main() {{
    double pre_in[{n}] = {{{_values(pre)}}};
    double g_in[{n}] = {{{_values(g)}}};
    {pre_t} pre[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; gy[i] = g_in[i]; }}
    nnet::relu_backpass<cfg>(gy, gx, pre);
    for (int i = 0; i < {n}; i++) printf("%.12f ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, src).split(), dtype=float)


def test_the_gradient_passes_where_the_input_is_positive(tmp_path):
    pre = np.array([-2.0, -0.001, 0.0, 0.001, 0.5, 3.0])  # includes exactly 0: Keras' derivative there is 0
    g = np.array([1.0, 2.0, 3.0, -4.0, 0.25, -0.75])
    np.testing.assert_allclose(_run_relu(tmp_path, pre, g), _keras_relu_backward(pre, g), atol=1e-12)


def test_random_values_match_keras(tmp_path):
    rng = np.random.default_rng(0)
    pre = np.round(rng.uniform(-3, 3, 20) * 1024) / 1024
    g = rng.uniform(-1, 1, 20)
    np.testing.assert_allclose(_run_relu(tmp_path, pre, g), _keras_relu_backward(pre, g), atol=1e-9)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    # in_grad_t is ap_fixed<8,3>: a gradient of 6 saturates to 3.96875 where the input is positive, and 0 stays 0
    pre, g = np.array([1.0, -1.0, 2.0]), np.array([6.0, 6.0, -6.0])
    got = _run_relu(tmp_path, pre, g, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5, 0.0, -4.0], atol=1e-12)


def _keras_dense_relu(weights, bias, x, g):
    """The oracle of Dense -> ReLU: Keras' backward with upstream gradient g at the ReLU output, then SGD on the mean."""
    import tensorflow as tf

    dense = keras.layers.Dense(N_OUT, dtype='float64')
    dense.build((None, N_IN))
    dense.set_weights([weights, bias])
    relu = keras.layers.Activation('relu', dtype='float64')
    x_t = tf.constant(x)
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x_t)
        pre = dense(x_t)
        y = relu(pre)
    dx = tape.gradient(y, x_t, output_gradients=tf.constant(g)).numpy()
    dw, db = tape.gradient(y, [dense.kernel, dense.bias], output_gradients=tf.constant(g))
    optimizer = keras.optimizers.SGD(learning_rate=0.125)
    optimizer.apply_gradients([(dw / len(x), dense.kernel), (db / len(x), dense.bias)])
    return pre.numpy(), dx, np.array(dense.kernel), np.array(dense.bias)


def test_relu_then_dense_equals_keras_dense_relu(tmp_path):
    rng = np.random.default_rng(1)
    weights, bias = rng.uniform(-1, 1, (N_IN, N_OUT)), rng.uniform(-0.5, 0.5, N_OUT)
    x = np.round(rng.uniform(-2, 2, (4, N_IN)) * 1024) / 1024
    g = rng.uniform(-1, 1, (4, N_OUT))
    pre, want_dx, want_w, want_b = _keras_dense_relu(weights, bias, x, g)
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': 0.125})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    calls = '\n'.join(
        f"""    {{ double x_in[{N_IN}] = {{{_values(x[s])}}}; double pre_in[{N_OUT}] = {{{_values(pre[s])}}};
      double g_in[{N_OUT}] = {{{_values(g[s])}}};
      for (int i = 0; i < {N_IN}; i++) xs[i] = x_in[i];
      for (int j = 0; j < {N_OUT}; j++) {{ pres[j] = pre_in[j]; gy[j] = g_in[j]; }}
      nnet::relu_backpass<relu_cfg>(gy, gz, pres);
      nnet::dense_backpass<dense_cfg>(gz, gx, xs, w, b, {'true' if s == 3 else 'false'}, hyper);
      for (int i = 0; i < {N_IN}; i++) printf("%.12f ", (double)gx[i]);
      printf("\\n"); }}"""
        for s in range(4)
    )
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/relu_backprop.h"
#include "autograd/dense_backprop.h"
typedef {scalar.cpp} opt_scalar_t;
typedef {WIDE} wide_t;
struct relu_cfg {{ static const unsigned n_in = {N_OUT}; typedef wide_t grad_t; typedef wide_t in_grad_t; }};
struct dense_cfg {{
    static const unsigned n_in = {N_IN}; static const unsigned n_out = {N_OUT};
    static const bool trained = true; static const bool needs_input_grad = true;
    static const unsigned batch_size = 4; static const unsigned batch_log2 = 2;
    typedef wide_t weight_t; typedef wide_t bias_t; typedef wide_t grad_t; typedef wide_t in_grad_t;
    typedef wide_t grad_accum_t; typedef wide_t opt_m_t; typedef wide_t opt_v_t; typedef autograd::Sgd rule_t;
}};
int main() {{
    double w_in[{N_IN * N_OUT}] = {{{_values(weights)}}};
    double b_in[{N_OUT}] = {{{_values(bias)}}};
    wide_t w[{N_IN * N_OUT}], b[{N_OUT}], gy[{N_OUT}], gz[{N_OUT}], gx[{N_IN}];
    ap_fixed<24, 12> xs[{N_IN}];
    ap_fixed<24, 10> pres[{N_OUT}];
    for (int i = 0; i < {N_IN * N_OUT}; i++) w[i] = w_in[i];
    for (int j = 0; j < {N_OUT}; j++) b[j] = b_in[j];
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = 0.125; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{calls}
    for (int i = 0; i < {N_IN * N_OUT}; i++) printf("%.12f ", (double)w[i]);
    printf("\\n");
    for (int j = 0; j < {N_OUT}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
}}
"""
    lines = [np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, src).splitlines()]
    np.testing.assert_allclose(np.array(lines[:4]), want_dx, atol=1e-6)
    np.testing.assert_allclose(lines[4].reshape(N_IN, N_OUT), want_w, atol=1e-6)
    np.testing.assert_allclose(lines[5], want_b, atol=1e-6)


def test_the_relu_activation_has_a_backward_kernel_in_the_plan(tmp_path):
    from hls4ml.trainable.backward import plan_backward

    inp = keras.Input((N_IN,), name='x')
    hidden = keras.layers.Dense(N_OUT, activation='relu', name='hid')(inp)
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [('out', 'dense'), ('hid_relu', 'relu'), ('hid', 'dense')]
