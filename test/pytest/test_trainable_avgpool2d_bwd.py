"""AVGPOOL2D-BWD-P: the gradient of an output pixel is spread over its window (any size), against Keras."""

import keras
import numpy as np
import pytest
from test_trainable_maxpool2d_bwd import QUANTUM, WIDE, _geometry
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward


def _keras_backward(geometry, g, padding='valid'):
    import tensorflow as tf

    layer = keras.layers.AveragePooling2D(
        (geometry['pool_height'], geometry['pool_width']), strides=(geometry['stride_height'], geometry['stride_width']),
        padding=padding, dtype='float64',
    )  # fmt: skip
    x_t = tf.constant(np.zeros((1, geometry['in_height'], geometry['in_width'], geometry['n_filt'])))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, geometry, g, in_grad_t=WIDE):
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_filt']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/avgpool2d_backprop.h"
struct cfg {{
{fields}    static const bool count_pad = false;
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
int main() {{
    double g_in[{n_out}] = {{{values}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gx[{n_in}];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::avgpool2d_backpass<cfg>(gy, gx);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


@pytest.mark.parametrize(
    'height,width,pool,strides,padding',
    [
        (6, 6, (2, 2), None, 'valid'),
        (8, 8, (8, 8), None, 'valid'),  # the pooling at the end of ResNet-8
        (7, 5, (3, 3), (2, 2), 'valid'),
        (6, 7, (2, 3), (1, 2), 'valid'),
        (5, 7, (3, 3), (2, 2), 'same'),  # windows in the padding: it is not counted (Keras, and count_pad false in hls4ml)
        (5, 5, (2, 2), None, 'same'),
    ],
    ids=['2x2', '8x8', '3x3_overlapping', '2x3_rectangular', '3x3_same', '2x2_same'],
)
def test_the_gradient_equals_keras(tmp_path, height, width, pool, strides, padding):
    geometry = _geometry(height=height, width=width, channels=2, pool=pool, strides=strides, padding=padding)
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    g = np.random.default_rng(height + width).uniform(-1, 1, n_out)
    np.testing.assert_allclose(
        _firmware_backward(tmp_path, geometry, g), _keras_backward(geometry, g, padding), atol=8 * QUANTUM
    )


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    geometry = _geometry(height=2, width=2, channels=1)
    got = _firmware_backward(tmp_path, geometry, np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [1.5] * 4, atol=1e-12)


def _cnn():
    inp = keras.Input((8, 8, 2), name='x')
    conv = keras.layers.Conv2D(3, (3, 3), activation='relu', name='conv')(inp)
    pooled = keras.layers.AveragePooling2D((2, 2), name='pool')(conv)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(pooled)))


def test_average_pooling_is_in_the_plan(tmp_path):
    model = _cnn()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('pool', 'avgpool2d'), ('conv_relu', 'relu'), ('conv', 'conv2d')
    ]  # fmt: skip


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 8 * 8 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (8 * 8 * 2, 2)) * 0.1))
    return Bench(tmp_path_factory.mktemp('avgpool'), _cnn(), x, y, {'name': 'SGD', 'learning_rate': 0.03}, batch_size=4)


def test_a_cnn_with_average_pooling_trains_like_keras(bench):
    result = bench.check('cnn', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
