"""CONVT-BWD-P: Conv1DTranspose and Conv2DTranspose backward and the update of their weights, against Keras.

hls4ml computes the layer in blocks of stride positions and keeps its weights as a matrix of its own (a row for each
channel of each kernel element, ordered by the group of the element in a block): the kernels train that matrix, and the
tests read it back into Keras' kernel (``trainable_harness.conv_transpose_kernel``) to compare with Keras trained on the
same batches.
The input gradient reaches a convolution in front of the layer, so a wrong gradient shows in the weights of both.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward


def _model_2d(kernel=3, strides=2, padding='same', dilation=1, use_bias=True, activation=None):
    inp = keras.Input((4, 4, 2), name='x')
    conv = keras.layers.Conv2D(3, 3, padding='same', activation='relu', name='conv')(inp)
    up = keras.layers.Conv2DTranspose(
        2,
        kernel,
        strides=strides,
        padding=padding,
        dilation_rate=dilation,
        use_bias=use_bias,
        activation=activation,
        name='up',
    )(conv)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(up)))


def _model_1d(kernel=3, strides=2, padding='same', dilation=1):
    inp = keras.Input((6, 2), name='x')
    conv = keras.layers.Conv1D(3, 3, padding='same', activation='relu', name='conv')(inp)
    up = keras.layers.Conv1DTranspose(2, kernel, strides=strides, padding=padding, dilation_rate=dilation, name='up')(conv)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(up)))


# name -> (model, features of an input sample)
MODELS = {
    '2d_k3_s2_same': (lambda: _model_2d(), 32),
    '2d_k3_s2_valid': (lambda: _model_2d(padding='valid'), 32),
    '2d_k2_s2_valid': (lambda: _model_2d(kernel=2, padding='valid'), 32),  # no overlap between the blocks
    '2d_k3_s1_same': (lambda: _model_2d(strides=1), 32),
    '2d_k5_s3_valid': (
        lambda: _model_2d(kernel=5, strides=3, padding='valid'),
        32,
    ),  # more elements than positions in a block
    '2d_s21_same': (lambda: _model_2d(strides=(2, 1)), 32),
    '2d_no_bias': (lambda: _model_2d(use_bias=False), 32),
    '2d_dilated': (lambda: _model_2d(strides=1, dilation=2, padding='valid'), 32),  # Keras: no stride with a dilation
    '1d_k3_s2_same': (lambda: _model_1d(), 12),
    '1d_k4_s2_valid': (lambda: _model_1d(kernel=4, padding='valid'), 12),
}


def data(features):
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, features)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (features, 2)) * 0.2))


@pytest.mark.parametrize('name', ['2d_k3_s2_same', '1d_k3_s2_same'])
def test_a_transposed_convolution_is_in_the_plan(tmp_path, name):
    build, _ = MODELS[name]
    model = build()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan][1:] == [
        ('up', 'conv_transpose'),
        ('conv_relu', 'relu'),
        ('conv', 'conv2d' if name.startswith('2d') else 'conv1d'),
    ]


def test_the_resource_strategy_is_refused(tmp_path):
    model = _model_2d()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    config['LayerName']['up']['Strategy'] = 'Resource'
    hls_model = convert(model, config, tmp_path / 'prj')
    with pytest.raises(BackwardSupportError, match='Latency strategy of a transposed convolution'):
        plan_backward(hls_model)


@pytest.mark.parametrize('name', list(MODELS))
def test_a_model_with_a_transposed_convolution_trains_like_keras(tmp_path, name):
    compiler()
    build, features = MODELS[name]
    keras.utils.set_random_seed(0)
    x, y = data(features)
    bench = Bench(tmp_path, build(), x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4)
    result = bench.check(name, tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['up/kernel']['update'] > 1e-3 and result['tensors']['conv/kernel']['update'] > 1e-3


def test_adam_trains_the_matrix_like_keras(tmp_path):
    compiler()
    keras.utils.set_random_seed(0)
    x, y = data(32)
    bench = Bench(tmp_path, _model_2d(), x, y, {'name': 'Adam', 'learning_rate': 2**-6}, batch_size=4)
    result = bench.check('adam', tier='narrow', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['up/kernel']['update'] > 1e-3
