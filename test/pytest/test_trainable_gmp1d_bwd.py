"""GMP1D-BWD-P: global max pooling 1D routes the gradient of a channel to the position of its maximum, against Keras.

The GlobalMaxPooling2D kernel on a config of height 1. Keras' GlobalMaxPooling1D (a reduce_max) splits the gradient equally
among the positions that tie for the maximum, unlike MaxPooling1D, which gives all of it to the first.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-31


def _keras_backward(x, g, keepdims=False):
    """x is (tokens, channels), g (channels,): Keras' GlobalMaxPooling1D backward."""
    import tensorflow as tf

    layer = keras.layers.GlobalMaxPooling1D(keepdims=keepdims, dtype='float64')
    x_t = tf.constant(x[None])
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, x, g, in_grad_t=WIDE):
    tokens, channels = x.shape
    n_in = x.size
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/gmp1d_backprop.h"
struct cfg {{
    static const unsigned n_in = {tokens};
    static const unsigned n_filt = {channels};
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
int main() {{
    double x_in[{n_in}] = {{{values(x)}}};
    double g_in[{channels}] = {{{values(g)}}};
    ap_fixed<24, 10> data[{n_in}];
    cfg::grad_t gy[{channels}];
    cfg::in_grad_t gx[{n_in}];
    for (int i = 0; i < {n_in}; i++) data[i] = x_in[i];
    for (int c = 0; c < {channels}; c++) gy[c] = g_in[c];
    nnet::gmp1d_backpass<cfg>(gy, gx, data);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


@pytest.mark.parametrize('shape', [(8, 3), (5, 2), (1, 4), (16, 1)], ids=['8x3', '5x2', '1x4', '16x1'])
def test_the_gradient_goes_to_the_maximum_like_keras(tmp_path, shape):
    rng = np.random.default_rng(sum(shape))
    x = np.round(rng.uniform(-3, 3, shape) * 1024) / 1024
    g = rng.uniform(-1, 1, shape[1])
    np.testing.assert_allclose(_firmware_backward(tmp_path, x, g), _keras_backward(x, g), atol=QUANTUM)


def test_keepdims_does_not_change_the_values():
    x = np.round(np.random.default_rng(0).uniform(-2, 2, (6, 2)) * 64) / 64
    g = np.array([0.5, -0.25])
    np.testing.assert_allclose(_keras_backward(x, g, keepdims=True), _keras_backward(x, g), atol=0)


def test_ties_share_the_gradient_equally_like_keras(tmp_path):
    x = np.zeros((6, 4))
    x[:, 0] = np.arange(6) / 8  # one maximum, at the last position
    x[1, 1] = x[4, 1] = 1.0  # two tied maxima
    x[:, 2] = -0.5  # all six positions tie
    x[0, 3] = x[2, 3] = x[5, 3] = 2.0  # three tied maxima, 1/3 of the gradient each: not exact in fixed point
    g = np.array([1.0, -0.75, 0.5, 0.25])
    got, oracle = _firmware_backward(tmp_path, x, g), _keras_backward(x, g)
    np.testing.assert_allclose(got, oracle, atol=QUANTUM)
    assert abs(got.reshape(6, 4)[1, 1] - (-0.375)) < QUANTUM  # half of -0.75
    assert abs(got.reshape(6, 4)[0, 2] - 0.5 / 6) < 2 * QUANTUM


def test_a_negative_maximum_is_found(tmp_path):
    x = -1 - np.arange(10).reshape(5, 2) / 4
    g = np.array([1.0, 2.0])
    np.testing.assert_allclose(_firmware_backward(tmp_path, x, g), _keras_backward(x, g), atol=QUANTUM)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    x = np.array([[0.0], [1.0], [1.0], [0.0]])  # two tied maxima
    got = _firmware_backward(tmp_path, x, np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [0.0, 3.0, 3.0, 0.0], atol=1e-12)
    got = _firmware_backward(tmp_path, x[:1], np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5], atol=1e-12)


def _model(keepdims=False, activation='relu'):
    inp = keras.Input((10, 2), name='x')
    conv = keras.layers.Conv1D(4, 3, padding='same', activation=activation, name='conv')(inp)
    pooled = keras.layers.GlobalMaxPooling1D(keepdims=keepdims, name='gmp')(conv)
    return keras.Model(
        inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(pooled) if keepdims else pooled)
    )


@pytest.mark.parametrize('keepdims', [False, True])
def test_global_max_pooling_1d_is_in_the_plan(tmp_path, keepdims):
    model = _model(keepdims)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('gmp', 'gmp1d'), ('conv_relu', 'relu'), ('conv', 'conv1d')
    ]  # fmt: skip


@pytest.mark.parametrize('keepdims', [False, True])
def test_a_cnn_with_global_max_pooling_1d_trains_like_keras(tmp_path, keepdims):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model(keepdims)
    kernel, bias = model.get_layer('conv').get_weights()
    bias[0] = -50.0  # a filter that is always off: its channel is all zeros, ten times over a tie
    model.get_layer('conv').set_weights([kernel, bias])
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 20)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (20, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4)
    result = bench.check('cnn1d', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
