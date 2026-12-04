"""DWCONV1D-BWD-P: backward through a DepthwiseConv1D layer (channels-last, io_parallel) and its update, against Keras.

The kernel is the DepthwiseConv2D kernel on the 1D config seen as a config of height 1 (like the Conv1D one), so the
networks here check the 1D geometry (same and valid padding, strides, layers without a bias) end to end: the layer in
front of the depthwise convolution is trained too, so its weights are the check of the input gradient, and the weights of
the depthwise convolution itself the check of the update. hls4ml's depthwise forward kernel works with a depth multiplier
of 1 (refused above that) and a dilation is not read by the kernel (refused).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

TOKENS, CHANNELS = 10, 3


def _model(kernel=3, strides=1, padding='valid', use_bias=True, depth_multiplier=1):
    inp = keras.Input((TOKENS, CHANNELS), name='x')
    h = keras.layers.Dense(CHANNELS, name='front')(inp)
    h = keras.layers.DepthwiseConv1D(
        kernel, strides=strides, padding=padding, use_bias=use_bias, depth_multiplier=depth_multiplier, name='dw'
    )(h)
    h = keras.layers.Activation('relu', name='act')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def test_a_depthwise_convolution_is_in_the_plan(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan if step.layer.name in ('dw', 'front', 'act')] == [
        ('act', 'relu'), ('dw', 'depthwise_conv1d'), ('front', 'conv1d')
    ]  # fmt: skip


def _train(tmp_path, model, io_type='io_parallel'):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    n_in = TOKENS * CHANNELS
    x = np.round(rng.uniform(-1, 1, (8, n_in)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (n_in, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type=io_type)
    result = bench.check('dw1d', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    return result


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(),
        dict(padding='same'),
        dict(kernel=4, strides=2, padding='same'),
        dict(kernel=2, strides=3),
        dict(use_bias=False),
    ],
    ids=['valid', 'same', 'strided_same_even_kernel', 'strided_valid', 'no_bias'],
)
def test_a_network_with_a_depthwise_convolution_trains_like_keras(tmp_path, kwargs):
    result = _train(tmp_path, _model(**kwargs))
    tensors = result['tensors']
    assert {'dw/kernel', 'front/kernel', 'out/kernel'} <= set(tensors)
    assert ('dw/bias' in tensors) == kwargs.get('use_bias', True)
    assert tensors['dw/kernel']['update'] > 1e-4 and tensors['front/kernel']['update'] > 1e-4


def test_a_depth_multiplier_above_one_is_refused_before_a_file_is_written(tmp_path):
    model = _model(depth_multiplier=2)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    graph = convert(model, config, tmp_path / 'prj')
    with pytest.raises(BackwardSupportError, match='depth multiplier'):
        graph.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()


def test_a_dilated_depthwise_convolution_is_refused(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    graph = convert(model, config, tmp_path / 'prj')
    next(layer for layer in graph.get_layers() if layer.name == 'dw').set_attr('dilation', 2)
    with pytest.raises(BackwardSupportError, match='dilation'):
        graph.write()
