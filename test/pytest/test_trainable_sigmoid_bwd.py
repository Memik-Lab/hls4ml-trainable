"""SIGMOID-BWD-P: backward through sigmoid (io_parallel), against Keras.

The kernel reads the output of the forward pass (``dL/dx = g y (1 - y)``): the value the model computed, so no table is read
twice and the backward uses the very ``y`` of the forward. hls4ml's sigmoid is a table over [-8, 8) whose step is
16 / table_size, so the derivative follows Keras to about |1 - 2y| times the table error: the tests give the tables a large
size (the table tier of the integration tests), as for tanh and the softmax. A sigmoid that is the output of a model with a
binary cross-entropy loss is not a step of the backward at all: the loss is fused with it (LOSS-BCE).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_sigmoid_backward(x, g):
    """The oracle: Keras' sigmoid, backward with upstream gradient g."""
    import tensorflow as tf

    x_t = tf.constant(x)
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = keras.layers.Activation('sigmoid', dtype='float64')(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g)).numpy()


def _run_sigmoid(tmp_path, y, g, in_grad_t=WIDE):
    n = len(y)
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/sigmoid_backprop.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {WIDE} grad_t;
    typedef {WIDE} grad_accum_t;
    typedef {in_grad_t} in_grad_t;
}};
int main() {{
    double y_in[{n}] = {{{_values(y)}}};
    double g_in[{n}] = {{{_values(g)}}};
    ap_fixed<24, 4> y[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}];
    for (int i = 0; i < {n}; i++) {{ y[i] = y_in[i]; gy[i] = g_in[i]; }}
    nnet::sigmoid_backpass<cfg>(gy, gx, y);
    for (int i = 0; i < {n}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, src).split(), dtype=float)


def test_the_gradient_is_g_times_y_times_one_minus_y(tmp_path):
    rng = np.random.default_rng(0)
    y = np.round(1 / (1 + np.exp(-rng.uniform(-7, 7, 40))) * 2**16) / 2**16  # as the forward kernel holds it
    g = rng.uniform(-1, 1, 40)
    np.testing.assert_allclose(_run_sigmoid(tmp_path, y, g), g * y * (1 - y), atol=1e-9)


def test_the_gradient_matches_keras_to_the_resolution_of_y(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.uniform(-7, 7, 60)
    y = np.round(1 / (1 + np.exp(-x)) * 2**16) / 2**16
    g = rng.uniform(-1, 1, 60)
    # |d(y (1 - y))| <= |1 - 2y| 2^-17 for y rounded to 2^-16
    np.testing.assert_allclose(_run_sigmoid(tmp_path, y, g), _keras_sigmoid_backward(x, g), atol=1e-5)


def test_the_gradient_vanishes_where_the_output_saturates_and_is_a_quarter_in_the_middle(tmp_path):
    got = _run_sigmoid(tmp_path, np.array([1.0, 0.0, 0.5]), np.array([3.0, 3.0, 3.0]))
    np.testing.assert_allclose(got, [0.0, 0.0, 0.75], atol=1e-12)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    got = _run_sigmoid(tmp_path, np.array([0.5, 0.5]), np.array([24.0, -24.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5, -4.0], atol=1e-12)


def _model(output=False):
    inp = keras.Input((6,), name='x')
    h = keras.layers.Dense(5, name='hid')(inp)
    h = keras.layers.Activation('sigmoid', name='act')(h)
    return keras.Model(inp, h if output else keras.layers.Dense(2, name='out')(h))


def test_the_sigmoid_activation_is_in_the_plan(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [('out', 'dense'), ('act', 'sigmoid'), ('hid', 'dense')]


def _table(config):
    config['LayerName']['act']['table_size'] = 16384
    config['LayerName']['act']['Precision']['table'] = 'fixed<32,8,RND,SAT>'


def _data(n_out, seed=6):
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    return x, 1 / (1 + np.exp(-(x @ (rng.uniform(-1, 1, (6, n_out)) * 0.5))))


@pytest.mark.parametrize('output', [False, True], ids=['hidden', 'output'])
def test_a_network_with_sigmoid_trains_like_keras(tmp_path, output):
    keras.utils.set_random_seed(5)
    model = _model(output)
    model.get_layer('hid').set_weights([np.random.default_rng(5).uniform(-2, 2, (6, 5)), np.linspace(-1.5, 1.5, 5)])
    x, y = _data(5 if output else 2)
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-4}, batch_size=4, edit=_table)
    result = bench.check('sigmoid', tier='table', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
