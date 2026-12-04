"""MAXPOOL2D-BWD-P: the gradient goes to the arg-max of each window, recomputed from the saved input, against Keras."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32  # the gradients enter the kernel in the 48-bit type (32 fractional bits)


def _geometry(height=6, width=6, channels=2, pool=(2, 2), strides=None, padding='valid'):
    strides = strides or pool
    ph, pw = pool
    if padding == 'valid':
        out_h, out_w = (height - ph) // strides[0] + 1, (width - pw) // strides[1] + 1
        pads = (0, 0, 0, 0)
    else:  # TF's 'same': the odd pixel of padding goes to the bottom and the right
        out_h, out_w = -(-height // strides[0]), -(-width // strides[1])
        total_h, total_w = max((out_h - 1) * strides[0] + ph - height, 0), max((out_w - 1) * strides[1] + pw - width, 0)
        pads = (total_h // 2, total_h - total_h // 2, total_w // 2, total_w - total_w // 2)
    return dict(
        in_height=height, in_width=width, n_filt=channels, pool_height=ph, pool_width=pw, stride_height=strides[0],
        stride_width=strides[1], out_height=out_h, out_width=out_w, pad_top=pads[0], pad_bottom=pads[1], pad_left=pads[2],
        pad_right=pads[3],
    )  # fmt: skip


def _keras_backward(geometry, x, g, padding='valid'):
    import tensorflow as tf

    layer = keras.layers.MaxPooling2D(
        (geometry['pool_height'], geometry['pool_width']), strides=(geometry['stride_height'], geometry['stride_width']),
        padding=padding, dtype='float64',
    )  # fmt: skip
    x_t = tf.constant(x.reshape(1, geometry['in_height'], geometry['in_width'], geometry['n_filt']))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, geometry, x, g, in_grad_t=WIDE):
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_filt']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/maxpool2d_backprop.h"
struct cfg {{
{fields}    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
int main() {{
    double x_in[{n_in}] = {{{values(x)}}};
    double g_in[{n_out}] = {{{values(g)}}};
    ap_fixed<24, 12> data[{n_in}];
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gx[{n_in}];
    for (int i = 0; i < {n_in}; i++) data[i] = x_in[i];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::maxpool2d_backpass<cfg>(gy, gx, data);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


def _sample(seed, geometry):
    rng = np.random.default_rng(seed)
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_filt']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    return np.round(rng.uniform(-2, 2, n_in) * 1024) / 1024, rng.uniform(-1, 1, n_out)


@pytest.mark.parametrize(
    'pool,strides,padding',
    [
        ((2, 2), None, 'valid'),
        ((3, 3), (2, 2), 'valid'),
        ((2, 3), (1, 2), 'valid'),
        ((2, 2), None, 'same'),
        ((3, 3), (2, 2), 'same'),
    ],
    ids=['2x2', '3x3_overlapping', '2x3_rectangular', '2x2_same', '3x3_same'],
)
def test_the_gradient_equals_keras(tmp_path, pool, strides, padding):
    geometry = _geometry(
        height=5 if padding == 'same' else 6,
        width=7 if padding == 'same' else 6,
        pool=pool,
        strides=strides,
        padding=padding,
    )
    x, g = _sample(0, geometry)
    got = _firmware_backward(tmp_path, geometry, x, g)
    np.testing.assert_allclose(got, _keras_backward(geometry, x, g, padding), atol=QUANTUM)


def test_ties_go_to_the_first_maximum_as_in_keras(tmp_path):
    geometry = _geometry(height=4, width=4, channels=1)
    x = np.zeros(16)  # every window is a tie
    g = np.arange(1, 5, dtype=float)
    got = _firmware_backward(tmp_path, geometry, x, g)
    np.testing.assert_allclose(got, _keras_backward(geometry, x, g), atol=QUANTUM)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    geometry = _geometry(height=2, width=2, channels=1)
    x, g = np.array([0.0, 1.0, 0.5, -1.0]), np.array([6.0])
    got = _firmware_backward(tmp_path, geometry, x, g, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [0.0, 4.0 - 2**-5, 0.0, 0.0], atol=QUANTUM)


def _cnn():
    inp = keras.Input((8, 8, 2), name='x')
    conv = keras.layers.Conv2D(3, (3, 3), activation='relu', name='conv')(inp)
    pooled = keras.layers.MaxPooling2D((2, 2), name='pool')(conv)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(pooled)))


def test_a_pooling_layer_is_in_the_plan_without_parameters(tmp_path):
    model = _cnn()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('pool', 'maxpool2d'), ('conv_relu', 'relu'), ('conv', 'conv2d')
    ]  # fmt: skip


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 8 * 8 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (8 * 8 * 2, 2)) * 0.1))
    return Bench(tmp_path_factory.mktemp('maxpool'), _cnn(), x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4)


def test_a_cnn_with_max_pooling_trains_like_keras(bench):
    result = bench.check('cnn', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
