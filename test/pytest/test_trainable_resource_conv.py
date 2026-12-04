"""The training path of the Resource strategy for convolutions: a trained Conv2D layer of the Vitis backend takes
a copy of hls4ml's Resource kernel with the weights in a memory the update can write, widened so that the forward pass
reads what it needs each cycle; the backward pass and the update take one weight a cycle. Training with it is the
Latency strategy's training bit for bit. Everything else keeps hls4ml's kernels."""

import re

import keras
import numpy as np
import pytest
from trainable_quantized_utils import train_and_dump
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg

SHAPE, N_OUT = (6, 6, 2), 3
DEFAULT = 'fixed<16,6,RND,SAT>'
# the same in the training and the stock project; the accumulator holds every sum of these products exactly
TYPES = {
    'weight': 'fixed<10,3,RND,SAT>',
    'bias': 'fixed<10,3,RND,SAT>',
    'accum': 'fixed<32,12>',
    'result': 'fixed<16,6,RND,SAT>',
}
TRAINED = ('conv1', 'conv2', 'out')


def model_and_data(seed=5, samples=6):
    keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            keras.Input(SHAPE, name='x'),
            keras.layers.Conv2D(4, 3, activation='relu', name='conv1'),
            keras.layers.Conv2D(3, 3, strides=2, padding='same', activation='relu', name='conv2'),
            keras.layers.Flatten(name='flat'),
            keras.layers.Dense(N_OUT, name='out'),
        ]
    )
    rng = np.random.default_rng(seed)
    for layer in model.layers:
        if layer.weights:
            layer.set_weights([np.round(rng.uniform(-0.7, 0.7, w.shape) * 128) / 128 for w in layer.get_weights()])
    x = np.round(rng.uniform(-1, 1, (samples, *SHAPE)) * 256) / 256
    y = np.round(rng.uniform(-1, 1, (samples, N_OUT)) * 64) / 64
    return model, x, y


def flat(x):
    return x.reshape(len(x), -1)  # the training bench takes each sample flat, channels last


def project(path, strategy, factors=(3, 6, 4), trainable=True, frozen=(), optimizer=None):
    model = model_and_data()[0]
    if trainable:
        config = tcfg.config_from_keras_model(
            model,
            optimizer=optimizer or {'name': 'SGD', 'learning_rate': 0.25},
            loss='mse',
            batch_size=2,
            backend='Vitis',
        )
    else:
        import hls4ml

        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vitis')
    config['Model'].update({'Precision': {'default': DEFAULT}, 'ReuseFactor': 1, 'Strategy': strategy})
    layers = config.setdefault('LayerName', {})
    for name, factor in zip(TRAINED, factors):
        layers.setdefault(name, {})['ReuseFactor'] = factor
        layers[name].setdefault('Precision', {}).update(TYPES)  # a layer's own entries win
    for name in frozen:
        layers.setdefault(name, {})['Trainable'] = False
    return convert(model, config, path / 'prj', backend='Vitis')


def forward_calls(path, hls_model):
    hls_model.write()
    text = (path / 'prj' / 'firmware' / 'myproject.cpp').read_text()
    return re.findall(r'nnet::(conv_2d\w*_cl)<', text)


@pytest.mark.parametrize('factors', [(3, 6, 4), (9, 18, 12)])
def test_a_trained_convolution_takes_the_kernel_with_its_weights_in_ram(tmp_path, factors):
    calls = forward_calls(tmp_path, project(tmp_path, 'Resource', factors))
    assert calls == ['conv_2d_ram_cl', 'conv_2d_ram_cl']
    assert (tmp_path / 'prj' / 'firmware' / 'nnet_utils' / 'nnet_conv2d_resource_ram.h').exists()


def test_what_is_not_trained_keeps_the_convolutions_of_hls4ml(tmp_path):
    for name, hls_model, ram in (
        ('frozen', project(tmp_path / 'frozen', 'Resource', frozen=('conv2',)), 1),
        ('latency', project(tmp_path / 'latency', 'Latency'), 0),
        ('inference', project(tmp_path / 'inference', 'Resource', trainable=False), 0),
    ):
        calls = forward_calls(tmp_path / name, hls_model)
        assert len(calls) == 2 and calls.count('conv_2d_ram_cl') == ram, (name, calls)


@pytest.mark.parametrize('factors', [(1, 1, 1), (3, 6, 4), (9, 18, 12), (18, 36, 36)])
def test_the_ram_convolution_gives_the_outputs_of_hls4ml(tmp_path, factors):
    """The forward pass of the training step is that of hls4ml's own Resource kernel, bit for bit."""
    compiler()
    _, x, y = model_and_data()
    (tmp_path / 'stock').mkdir()
    stock = project(tmp_path / 'stock', 'Resource', factors, trainable=False)
    stock.compile()
    expected = stock.predict(np.ascontiguousarray(x))
    (tmp_path / 'train').mkdir()
    outputs, _ = train_and_dump(
        tmp_path / 'train',
        project(tmp_path / 'train', 'Resource', factors),
        flat(x),
        y,
        [(i, False) for i in range(len(x))],
        2,
    )
    assert np.array_equal(outputs, expected.reshape(outputs.shape))


def keras_order(values, name, shape, strategy):
    """The dump of a weight array in Keras' layout: the Resource strategy keeps it transposed, the outputs first."""
    if strategy != 'Resource':
        return values.reshape(shape)
    return np.moveaxis(values.reshape((shape[-1], *shape[:-1])), 0, -1)


def trained(path, strategy, optimizer=None):
    compiler()
    path.mkdir(parents=True)
    model, x, y = model_and_data()
    hls_model = project(path, strategy, optimizer=optimizer)
    shapes = {
        layer.get_weights('weight').name: model.get_layer(layer.name).get_weights()[0].shape
        for layer in hls_model.get_layers()
        if layer.name in TRAINED
    }
    order = [(i % 6, True) for i in range(12)]
    outputs, values = train_and_dump(path, hls_model, flat(x), y, order, 2)
    assert set(shapes) <= set(values)
    for name, value in list(values.items()):
        if name in shapes:
            values[name] = keras_order(value, name, shapes[name], strategy)
    return outputs, values, shapes


MOMENTUM = {'name': 'SGD', 'learning_rate': 0.125, 'momentum': 0.5}


@pytest.mark.parametrize('optimizer', [None, MOMENTUM], ids=['sgd', 'momentum'])
def test_training_convolutions_with_resource_is_training_with_latency(tmp_path, optimizer):
    latency = trained(tmp_path / 'latency', 'Latency', optimizer)
    resource = trained(tmp_path / 'resource', 'Resource', optimizer)
    assert np.array_equal(latency[0], resource[0])
    assert set(latency[1]) == set(resource[1])
    for name, value in latency[1].items():
        assert np.array_equal(value, resource[1][name]), name
    first = model_and_data()[0].get_layer('conv1').get_weights()[0]
    assert not np.array_equal(latency[1][next(iter(latency[2]))], first)  # the run did train
