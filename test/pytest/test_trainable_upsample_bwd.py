"""UPSAMPLE-BWD-P: UpSampling1D and UpSampling2D (nearest) sum the gradient over each block, against Keras.

hls4ml converts both to its Resize layer (its flat layout is channels-last; a 1D upsampling is a Resize of height 1) with the
nearest-neighbour kernel; integer factors, unequal factors allowed. Bilinear interpolation is refused.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_backward(layer, x_shape, g):
    """Keras' upsampling backward for an upstream gradient g of the shape of the output (batch of one)."""
    import tensorflow as tf

    x_t = tf.constant(np.zeros((1, *x_shape)))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, height, width, channels, factors, g, in_grad_t=WIDE):
    new_height, new_width = height * factors[0], width * factors[1]
    n_in, n_out = height * width * channels, new_height * new_width * channels
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/upsample_backprop.h"
struct cfg {{
    static const unsigned height = {height};
    static const unsigned width = {width};
    static const unsigned n_chan = {channels};
    static const unsigned new_height = {new_height};
    static const unsigned new_width = {new_width};
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
int main() {{
    double g_in[{n_out}] = {{{_values(g)}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gx[{n_in}];
    for (int i = 0; i < {n_out}; i++) gy[i] = g_in[i];
    nnet::upsample_backpass<cfg>(gy, gx);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


CASES_2D = [((3, 4, 2), (2, 2)), ((2, 3, 3), (2, 3)), ((4, 2, 1), (1, 2)), ((3, 3, 2), (3, 1)), ((1, 1, 2), (4, 4))]


@pytest.mark.parametrize('shape,size', CASES_2D, ids=[f'{s[0]}x{s[1]}_{s[2]}ch_x{z[0]}x{z[1]}' for s, z in CASES_2D])
def test_the_2d_gradient_is_the_block_sum_like_keras(tmp_path, shape, size):
    height, width, channels = shape
    g = np.random.default_rng(height * 10 + width).uniform(-1, 1, height * size[0] * width * size[1] * channels)
    got = _firmware_backward(tmp_path, height, width, channels, size, g)
    layer = keras.layers.UpSampling2D(size, dtype='float64')
    np.testing.assert_allclose(got, _keras_backward(layer, shape, g), atol=QUANTUM)


@pytest.mark.parametrize('width,channels,factor', [(5, 3, 2), (4, 1, 3), (1, 2, 5)])
def test_the_1d_gradient_is_the_block_sum_like_keras(tmp_path, width, channels, factor):
    g = np.random.default_rng(width).uniform(-1, 1, width * factor * channels)
    got = _firmware_backward(tmp_path, 1, width, channels, (1, factor), g)
    layer = keras.layers.UpSampling1D(factor, dtype='float64')
    np.testing.assert_allclose(got, _keras_backward(layer, (width, channels), g), atol=QUANTUM)


def test_the_block_sum_is_converted_to_the_type_of_the_layer_below(tmp_path):
    got = _firmware_backward(
        tmp_path, 1, 1, 1, (2, 2), np.array([1.0, 1.5, 2.0, 2.5]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>'
    )
    np.testing.assert_allclose(got, [4.0 - 2**-5], atol=1e-12)  # 7 saturates
    got = _firmware_backward(
        tmp_path, 1, 1, 1, (2, 2), np.array([0.5, 0.5, 0.25, 0.25]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>'
    )
    np.testing.assert_allclose(got, [1.5], atol=1e-12)


def _model(layer, shape=(4, 5, 2)):
    """A trainable layer in front of the upsampling, so that the gradient has to cross it: a convolution for an image, a
    Dense layer reshaped to tokens for a sequence (the 1D convolution has its own rows)."""
    if len(shape) == 3:
        inp = keras.Input(shape, name='x')
        h = keras.layers.Conv2D(3, 3, padding='same', name='first')(inp)
    else:
        inp = keras.Input((int(np.prod(shape)),), name='x')
        h = keras.layers.Reshape(shape, name='tokens')(keras.layers.Dense(int(np.prod(shape)), name='first')(inp))
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(layer(h))))


def test_the_upsampling_layers_are_in_the_plan(tmp_path):
    model = _model(keras.layers.UpSampling2D((2, 3), name='up'))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('up', 'upsample'), ('first', 'conv2d')
    ]  # fmt: skip


def test_bilinear_interpolation_is_refused_before_a_file_is_written(tmp_path):
    model = _model(keras.layers.UpSampling2D((2, 2), interpolation='bilinear', name='up'))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    with pytest.raises(BackwardSupportError, match='nearest'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()


@pytest.mark.parametrize(
    'layer,shape',
    [(keras.layers.UpSampling2D((2, 3), name='up'), (4, 5, 2)), (keras.layers.UpSampling1D(2, name='up'), (6, 2))],
    ids=['2d', '1d'],
)
def test_a_network_with_upsampling_trains_like_keras(tmp_path, layer, shape):
    keras.utils.set_random_seed(0)
    model = _model(layer, shape)
    n = int(np.prod(shape))
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, n)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (n, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4)
    result = bench.check('upsample', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'first/kernel', 'out/kernel'} <= set(result['tensors'])
