"""LEAKYRELU-SELU-LINEAR-BWD-P: backward through LeakyReLU, SELU and the linear activation (io_parallel), against Keras.

* LeakyReLU: ``dL/dx = g`` for x > 0 and ``alpha g`` otherwise (Keras' derivative at 0 is alpha: the same test as hls4ml's
  forward kernel, ``x > 0``). The slope is held in the layer's parameter type, the same value the forward multiplies by.
* SELU: ``dL/dx = lambda g`` for x >= 0 and ``(y + lambda alpha) g`` below, with y the output of the forward pass
  (Keras' derivative at 0 is lambda, the test of hls4ml's forward kernel is x >= 0). The branch is read from the input,
  the value from the output; hls4ml's forward is a table for the negative side, so the derivative follows Keras to its
  resolution.
* linear: hls4ml removes a linear Activation (and a Dropout of rate 0), so the gradient has nothing to cross; a model with
  one trains like Keras, and a linear Activation that is somehow kept is an identity of the backward walk.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import kinds
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
SELU_LAMBDA = 1.0507009873554805
SELU_ALPHA = 1.6732632423543772


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_backward(activation, x, g):
    import tensorflow as tf

    x_t = tf.constant(x)
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = activation(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g)).numpy()


def _run_leaky(tmp_path, pre, g, alpha, param_t='ap_fixed<32,8,AP_RND,AP_SAT>', in_grad_t=WIDE):
    n = len(pre)
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/leaky_relu_backprop.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {WIDE} grad_t;
    typedef {WIDE} grad_accum_t;
    typedef {in_grad_t} in_grad_t;
    typedef {param_t} param_t;
    static constexpr double leaky_alpha = {alpha!r};
}};
int main() {{
    double pre_in[{n}] = {{{_values(pre)}}};
    double g_in[{n}] = {{{_values(g)}}};
    ap_fixed<24, 10> pre[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; gy[i] = g_in[i]; }}
    nnet::leaky_relu_backpass<cfg>(gy, gx, pre);
    for (int i = 0; i < {n}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, src).split(), dtype=float)


def _run_selu(tmp_path, pre, out, g, in_grad_t=WIDE):
    n = len(pre)
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/selu_backprop.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {WIDE} grad_t;
    typedef {WIDE} grad_accum_t;
    typedef {in_grad_t} in_grad_t;
}};
int main() {{
    double pre_in[{n}] = {{{_values(pre)}}};
    double out_in[{n}] = {{{_values(out)}}};
    double g_in[{n}] = {{{_values(g)}}};
    ap_fixed<24, 10> pre[{n}];
    ap_fixed<24, 6> out[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; out[i] = out_in[i]; gy[i] = g_in[i]; }}
    nnet::selu_backpass<cfg>(gy, gx, pre, out);
    for (int i = 0; i < {n}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, src).split(), dtype=float)


@pytest.mark.parametrize('alpha', [0.2, 0.25, 0.01])
def test_leaky_relu_backward_equals_keras(tmp_path, alpha):
    rng = np.random.default_rng(0)
    pre = np.round(rng.uniform(-4, 4, 40) * 1024) / 1024
    pre[:3] = [0.0, 2**-10, -(2**-10)]  # the corner: Keras' derivative at 0 is alpha
    g = rng.uniform(-1, 1, 40)
    got = _run_leaky(tmp_path, pre, g, alpha)
    oracle = _keras_backward(keras.layers.LeakyReLU(negative_slope=alpha, dtype='float64'), pre, g)
    np.testing.assert_allclose(got, oracle, atol=2**-20)  # the slope is alpha rounded to the parameter type


def test_leaky_relu_uses_the_slope_the_forward_multiplies_by(tmp_path):
    # alpha 0.2 in a parameter type with 4 fractional bits is 0.1875 (round to nearest: 3.2 sixteenths -> 3)
    got = _run_leaky(tmp_path, np.array([-1.0, 1.0]), np.array([1.0, 1.0]), 0.2, param_t='ap_ufixed<4,0,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [0.1875, 1.0], atol=1e-12)


def test_leaky_relu_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    got = _run_leaky(tmp_path, np.array([1.0, -1.0]), np.array([6.0, 6.0]), 0.5, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5, 3.0], atol=1e-12)


def test_selu_backward_equals_keras_to_the_resolution_of_the_output(tmp_path):
    rng = np.random.default_rng(1)
    pre = np.round(rng.uniform(-6, 4, 60) * 1024) / 1024
    pre[:3] = [0.0, 2**-10, -(2**-10)]
    out = np.round(SELU_LAMBDA * np.where(pre > 0, pre, SELU_ALPHA * np.expm1(pre)) * 2**16) / 2**16
    g = rng.uniform(-1, 1, 60)
    oracle = _keras_backward(keras.layers.Activation('selu', dtype='float64'), pre, g)
    np.testing.assert_allclose(_run_selu(tmp_path, pre, out, g), oracle, atol=2**-15)


def test_selu_reads_the_branch_from_the_input_not_from_the_output(tmp_path):
    # a negative input whose table output is 0 (the first bin of the table) is on the negative branch: y + lambda alpha
    got = _run_selu(tmp_path, np.array([-(2**-10), 2**-10]), np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    np.testing.assert_allclose(got, [SELU_LAMBDA * SELU_ALPHA, SELU_LAMBDA], atol=2**-20)


def _activation_model(layer):
    inp = keras.Input((6,), name='x')
    h = layer(keras.layers.Dense(5, name='hid')(inp))
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


@pytest.mark.parametrize(
    'layer,kind',
    [
        (keras.layers.LeakyReLU(negative_slope=0.25, name='act'), 'leaky_relu'),
        (keras.layers.Activation('selu', name='act'), 'selu'),
    ],
    ids=['leaky_relu', 'selu'],
)
def test_the_activations_are_in_the_plan(tmp_path, layer, kind):
    model = _activation_model(layer)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [('out', 'dense'), ('act', kind), ('hid', 'dense')]


def _selu_table(config):
    config['LayerName']['act']['table_size'] = 16384
    config['LayerName']['act']['Precision']['table'] = 'fixed<32,8,RND,SAT>'


def _train(tmp_path, layer, edit=None, tier='wide'):
    keras.utils.set_random_seed(5)
    model = _activation_model(layer)
    model.get_layer('hid').set_weights([np.random.default_rng(5).uniform(-2, 2, (6, 5)), np.linspace(-1.5, 1.5, 5)])
    rng = np.random.default_rng(6)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6, 2)) * 0.3))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=edit)
    result = bench.check('act', tier=tier, epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3


def test_a_network_with_leaky_relu_trains_like_keras(tmp_path):
    _train(tmp_path, keras.layers.LeakyReLU(negative_slope=0.25, name='act'))


def test_a_network_with_selu_trains_like_keras(tmp_path):
    _train(tmp_path, keras.layers.Activation('selu', name='act'), edit=_selu_table, tier='table')


@pytest.mark.parametrize(
    'layer',
    [keras.layers.Activation('linear', name='act'), keras.layers.Dropout(0.0, name='act')],
    ids=['linear_activation', 'dropout_rate_0'],
)
def test_a_network_with_a_linear_activation_trains_like_keras(tmp_path, layer):
    _train(tmp_path, layer)


def test_a_linear_activation_that_is_kept_is_an_identity_of_the_backward_walk():
    class Node:
        class_name = 'Activation'

        def get_attr(self, key, default=None):
            return 'linear' if key == 'activation' else default

    kind = kinds.kind_of(Node())
    assert kind is not None and kind.identity and kind.name == 'linear'
