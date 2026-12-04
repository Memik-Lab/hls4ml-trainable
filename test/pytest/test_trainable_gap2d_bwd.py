"""GAP2D-BWD-P: global average pooling 2D spreads the gradient of a channel uniformly over its pixels, against Keras."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32


def _keras_backward(height, width, channels, g, keepdims=False):
    import tensorflow as tf

    layer = keras.layers.GlobalAveragePooling2D(keepdims=keepdims, dtype='float64')
    x_t = tf.constant(np.zeros((1, height, width, channels)))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, height, width, channels, g, in_grad_t=WIDE):
    n_in = height * width * channels
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/gap2d_backprop.h"
struct cfg {{
    static const unsigned in_height = {height};
    static const unsigned in_width = {width};
    static const unsigned n_filt = {channels};
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
int main() {{
    double g_in[{channels}] = {{{values}}};
    cfg::grad_t gy[{channels}];
    cfg::in_grad_t gx[{n_in}];
    for (int c = 0; c < {channels}; c++) gy[c] = g_in[c];
    nnet::gap2d_backpass<cfg>(gy, gx);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


@pytest.mark.parametrize(
    'height,width,channels', [(4, 4, 3), (3, 5, 2), (1, 1, 4), (7, 2, 1)], ids=['4x4', '3x5_odd_area', '1x1', '7x2']
)
def test_the_gradient_equals_keras(tmp_path, height, width, channels):
    g = np.random.default_rng(height * 10 + width).uniform(-1, 1, channels)
    got = _firmware_backward(tmp_path, height, width, channels, g)
    np.testing.assert_allclose(got, _keras_backward(height, width, channels, g), atol=QUANTUM)


def test_keepdims_does_not_change_the_values():
    g = np.array([0.5, -0.25])
    np.testing.assert_allclose(_keras_backward(2, 2, 2, g, keepdims=True), _keras_backward(2, 2, 2, g), atol=0)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    got = _firmware_backward(tmp_path, 2, 2, 1, np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [1.5] * 4, atol=1e-12)  # 6 / 4, representable: nothing to saturate
    got = _firmware_backward(tmp_path, 1, 1, 1, np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5], atol=1e-12)  # 6 / 1 saturates


def _cnn(keepdims=False):
    inp = keras.Input((6, 6, 2), name='x')
    conv = keras.layers.Conv2D(4, (3, 3), activation='relu', name='conv')(inp)
    pooled = keras.layers.GlobalAveragePooling2D(keepdims=keepdims, name='gap')(conv)
    return keras.Model(
        inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(pooled) if keepdims else pooled)
    )


@pytest.mark.parametrize('keepdims', [False, True])
def test_global_average_pooling_is_in_the_plan(tmp_path, keepdims):
    model = _cnn(keepdims)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('gap', 'gap2d'), ('conv_relu', 'relu'), ('conv', 'conv2d')
    ]  # fmt: skip


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 2, 2)) * 0.2))
    return Bench(tmp_path_factory.mktemp('gap'), _cnn(), x, y, {'name': 'SGD', 'learning_rate': 0.05}, batch_size=4)


def test_a_cnn_with_global_average_pooling_trains_like_keras(bench):
    result = bench.check('cnn', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
