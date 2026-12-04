"""ZEROPAD-BWD-P: ZeroPadding2D backward crops the padding off the gradient, against Keras."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32


def _geometry(height, width, channels, padding):
    (top, bottom), (left, right) = padding
    return dict(
        in_height=height, in_width=width, n_chan=channels, out_height=height + top + bottom, out_width=width + left + right,
        pad_top=top, pad_bottom=bottom, pad_left=left, pad_right=right,
    )  # fmt: skip


def _keras_backward(geometry, padding, g):
    import tensorflow as tf

    layer = keras.layers.ZeroPadding2D(padding, dtype='float64')
    x_t = tf.constant(np.zeros((1, geometry['in_height'], geometry['in_width'], geometry['n_chan'])))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, geometry, g, in_grad_t=WIDE):
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_chan']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_chan']
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/zeropad2d_backprop.h"
struct cfg {{
{fields}    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
int main() {{
    double g_in[{n_out}] = {{{values}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gx[{n_in}];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::zeropad2d_backpass<cfg>(gy, gx);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


@pytest.mark.parametrize(
    'padding',
    [((1, 1), (1, 1)), ((2, 0), (0, 3)), ((0, 2), (1, 0)), ((1, 2), (3, 1))],
    ids=['1_all', 'top2_right3', 'bottom2_left1', 'mixed'],
)
def test_the_gradient_is_the_cropped_gradient_as_in_keras(tmp_path, padding):
    geometry = _geometry(4, 5, 3, padding)
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_chan']
    g = np.random.default_rng(1).uniform(-1, 1, n_out)
    np.testing.assert_allclose(
        _firmware_backward(tmp_path, geometry, g), _keras_backward(geometry, padding, g), atol=QUANTUM
    )


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    geometry = _geometry(1, 1, 1, ((1, 1), (1, 1)))
    g = np.zeros(9)
    g[4] = 6.0  # the one pixel that is not padding
    got = _firmware_backward(tmp_path, geometry, g, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5], atol=1e-12)


def _model():
    inp = keras.Input((5, 5, 2), name='x')
    h = keras.layers.Conv2D(3, 3, activation='relu', name='first')(inp)
    h = keras.layers.ZeroPadding2D(((1, 1), (2, 0)), name='pad')(h)
    h = keras.layers.Conv2D(3, 2, name='second')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def test_zero_padding_is_in_the_plan_without_parameters(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('second', 'conv2d'), ('pad', 'zeropad2d'), ('first_relu', 'relu'), ('first', 'conv2d')
    ]  # fmt: skip


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 5 * 5 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (5 * 5 * 2, 2)) * 0.2))
    return Bench(tmp_path_factory.mktemp('zeropad'), _model(), x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4)


def test_a_network_with_zero_padding_in_the_middle_trains_like_keras(bench):
    result = bench.check('pad', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'first/kernel', 'second/kernel', 'out/kernel'} <= set(result['tensors'])  # the gradient crossed the padding
