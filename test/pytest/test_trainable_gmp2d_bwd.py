"""GMP2D-BWD-P: global max pooling 2D routes the gradient of a channel to the position of its maximum, against Keras.

Keras' GlobalMaxPooling2D (a reduce_max) splits the gradient equally among the positions that tie for the maximum, unlike
MaxPooling2D, which gives all of it to the first: the kernel does what Keras does (an earlier kernel took the first).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-31


def _keras_backward(x, g):
    """x is (height, width, channels), g (channels,): Keras' GlobalMaxPooling2D backward."""
    import tensorflow as tf

    layer = keras.layers.GlobalMaxPooling2D(dtype='float64')
    x_t = tf.constant(x[None])
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g[None])).numpy().ravel()


def _firmware_backward(tmp_path, x, g, in_grad_t=WIDE):
    height, width, channels = x.shape
    n_in = x.size
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/gmp2d_backprop.h"
struct cfg {{
    static const unsigned in_height = {height};
    static const unsigned in_width = {width};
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
    nnet::gmp2d_backpass<cfg>(gy, gx, data);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


@pytest.mark.parametrize('shape', [(4, 4, 3), (3, 5, 2), (1, 7, 4), (6, 1, 2)], ids=['4x4', '3x5', '1x7', '6x1'])
def test_the_gradient_goes_to_the_maximum_like_keras(tmp_path, shape):
    rng = np.random.default_rng(sum(shape))
    x = np.round(rng.uniform(-3, 3, shape) * 1024) / 1024
    g = rng.uniform(-1, 1, shape[2])
    np.testing.assert_allclose(_firmware_backward(tmp_path, x, g), _keras_backward(x, g), atol=QUANTUM)


def test_ties_share_the_gradient_equally_like_keras(tmp_path):
    x = np.zeros((3, 3, 4))
    x[:, :, 0] = np.arange(9).reshape(3, 3) / 8  # one maximum, at the last position
    x[0, 1, 1] = x[2, 2, 1] = 1.0  # two tied maxima
    x[:, :, 2] = -0.5  # all nine positions tie
    x[0, 0, 3] = x[1, 1, 3] = x[2, 0, 3] = 2.0  # three tied maxima, 1/3 of the gradient each: not exact in fixed point
    g = np.array([1.0, -0.75, 0.5, 0.25])
    got, oracle = _firmware_backward(tmp_path, x, g), _keras_backward(x, g)
    np.testing.assert_allclose(got, oracle, atol=QUANTUM)
    assert abs(got.reshape(3, 3, 4)[0, 1, 1] - (-0.375)) < QUANTUM  # half of -0.75
    assert abs(got.reshape(3, 3, 4)[0, 0, 2] - 0.5 / 9) < 2 * QUANTUM


def test_a_negative_maximum_is_found(tmp_path):
    x = -1 - np.arange(12).reshape(2, 3, 2) / 4
    g = np.array([1.0, 2.0])
    np.testing.assert_allclose(_firmware_backward(tmp_path, x, g), _keras_backward(x, g), atol=QUANTUM)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    x = np.array([[[0.0], [1.0]], [[1.0], [0.0]]])  # two tied maxima
    got = _firmware_backward(tmp_path, x, np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [0.0, 3.0, 3.0, 0.0], atol=1e-12)
    got = _firmware_backward(tmp_path, x[:1, :1], np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5], atol=1e-12)


def _cnn(activation='relu'):
    inp = keras.Input((6, 6, 2), name='x')
    conv = keras.layers.Conv2D(4, (3, 3), activation=activation, name='conv')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.GlobalMaxPooling2D(name='gmp')(conv)))


def test_global_max_pooling_is_in_the_plan(tmp_path):
    model = _cnn()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('gmp', 'gmp2d'), ('conv_relu', 'relu'), ('conv', 'conv2d')
    ]  # fmt: skip


@pytest.mark.parametrize('activation', ['relu', None], ids=['after_relu', 'plain'])
def test_a_cnn_with_global_max_pooling_trains_like_keras(tmp_path, activation):
    keras.utils.set_random_seed(0)
    model = _cnn(activation)
    if activation == 'relu':  # a filter that is always off: its channel is all zeros, nine times over a tie
        kernel, bias = model.get_layer('conv').get_weights()
        bias[0] = -50.0
        model.get_layer('conv').set_weights([kernel, bias])
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 2, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4)
    result = bench.check('cnn', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
