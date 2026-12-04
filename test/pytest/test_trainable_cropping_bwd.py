"""CROP1D-BWD-P and CROP2D-BWD-P: Cropping1D and Cropping2D backward, the cropped border gets no gradient, against Keras.

The kernels are the dual of ZeroPadding's: the gradient of the output goes back to the pixels that were kept and is zero
elsewhere. Cropping1D is the 2D kernel on a config of height 1.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32


def _geometry_1d(width=9, channels=2, crop=(1, 2)):
    return dict(in_width=width, out_width=width - sum(crop), n_chan=channels, crop_left=crop[0], crop_right=crop[1])


def _geometry_2d(height=6, width=7, channels=2, crop=((1, 2), (2, 1))):
    return dict(
        in_height=height, in_width=width, out_height=height - sum(crop[0]), out_width=width - sum(crop[1]), n_chan=channels,
        crop_top=crop[0][0], crop_bottom=crop[0][1], crop_left=crop[1][0], crop_right=crop[1][1],
    )  # fmt: skip


def _sizes(geometry):
    if 'in_height' in geometry:
        return (
            geometry['in_height'] * geometry['in_width'] * geometry['n_chan'],
            geometry['out_height'] * geometry['out_width'] * geometry['n_chan'],
        )
    return geometry['in_width'] * geometry['n_chan'], geometry['out_width'] * geometry['n_chan']


def _keras_backward(geometry, g):
    import tensorflow as tf

    if 'in_height' in geometry:
        layer = keras.layers.Cropping2D(
            ((geometry['crop_top'], geometry['crop_bottom']), (geometry['crop_left'], geometry['crop_right'])),
            dtype='float64',
        )
        shape = (1, geometry['in_height'], geometry['in_width'], geometry['n_chan'])
    else:
        layer = keras.layers.Cropping1D((geometry['crop_left'], geometry['crop_right']), dtype='float64')
        shape = (1, geometry['in_width'], geometry['n_chan'])
    x_t = tf.constant(np.zeros(shape))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, geometry, g, in_grad_t=WIDE):
    n_in, n_out = _sizes(geometry)
    kernel = 'cropping2d' if 'in_height' in geometry else 'cropping1d'
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/{kernel}_backprop.h"
struct cfg {{
{fields}    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
int main() {{
    double g_in[{n_out}] = {{{values}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gx[{n_in}];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::{kernel}_backpass<cfg>(gy, gx);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


GEOMETRIES = {
    '1d': _geometry_1d(),
    '1d_left_only': _geometry_1d(width=6, crop=(2, 0)),
    '1d_nothing_cropped': _geometry_1d(width=4, crop=(0, 0)),
    '2d': _geometry_2d(),
    '2d_one_side': _geometry_2d(height=5, width=4, channels=3, crop=((0, 2), (0, 0))),
    '2d_one_pixel_left': _geometry_2d(height=4, width=5, channels=1, crop=((1, 1), (1, 1))),
}


@pytest.mark.parametrize('name', list(GEOMETRIES))
def test_the_gradient_equals_keras(tmp_path, name):
    geometry = GEOMETRIES[name]
    g = np.random.default_rng(len(name)).uniform(-1, 1, _sizes(geometry)[1])
    got = _firmware_backward(tmp_path, geometry, g)
    np.testing.assert_allclose(got, _keras_backward(geometry, g), atol=QUANTUM)


def test_the_cropped_border_gets_exactly_zero(tmp_path):
    geometry = _geometry_2d(height=5, width=5, channels=1, crop=((1, 1), (1, 1)))
    got = _firmware_backward(tmp_path, geometry, np.arange(1.0, 10.0)).reshape(5, 5)
    assert (got[0] == 0).all() and (got[-1] == 0).all() and (got[:, 0] == 0).all() and (got[:, -1] == 0).all()
    np.testing.assert_allclose(got[1:-1, 1:-1], np.arange(1.0, 10.0).reshape(3, 3), atol=QUANTUM)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    geometry = _geometry_1d(width=3, channels=1, crop=(1, 0))
    got = _firmware_backward(tmp_path, geometry, np.array([6.0, -6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [0.0, 4.0 - 2**-5, -4.0], atol=1e-12)


def _model_1d(crop=(1, 2)):
    inp = keras.Input((10, 2), name='x')
    conv = keras.layers.Conv1D(3, 3, padding='same', activation='relu', name='conv')(inp)
    cropped = keras.layers.Cropping1D(crop, name='crop')(conv)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(cropped)))


def _model_2d(crop=((1, 2), (2, 1))):
    inp = keras.Input((7, 8, 2), name='x')
    conv = keras.layers.Conv2D(3, 3, padding='same', activation='relu', name='conv')(inp)
    cropped = keras.layers.Cropping2D(crop, name='crop')(conv)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(cropped)))


MODELS = {'1d': (_model_1d, 10 * 2, 'cropping1d'), '2d': (_model_2d, 7 * 8 * 2, 'cropping2d')}


@pytest.mark.parametrize('name', list(MODELS))
def test_a_cropping_layer_is_in_the_plan_without_parameters(tmp_path, name):
    build, _, kind = MODELS[name]
    model = build()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('crop', kind), ('conv_relu', 'relu'), ('conv', 'conv1d' if name == '1d' else 'conv2d')
    ]  # fmt: skip


def data(features):
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, features)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (features, 2)) * 0.1))


@pytest.mark.parametrize('name', list(MODELS))
def test_a_cnn_with_cropping_trains_like_keras(tmp_path, name):
    compiler()
    build, features, _ = MODELS[name]
    keras.utils.set_random_seed(0)
    x, y = data(features)
    bench = Bench(tmp_path, build(), x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4)
    result = bench.check('cnn', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
