"""The training path of the Resource strategy: the weights of a trained Dense layer are in block memory that the
forward pass, the backward pass and the update share. hls4ml's Resource kernels put them in ROM, which an update cannot
write: a trained layer takes a copy of them with the weights in RAM, the same arithmetic. Training with it is the Latency
strategy's training bit for bit. Everything else keeps hls4ml's kernels."""

import keras
import numpy as np
import pytest
from trainable_quantized_utils import train_and_dump
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg

N_IN, HIDDEN, N_OUT = 8, 4, 3
DEFAULT = 'fixed<16,6,RND,SAT>'
# the same in the training and the stock project; the accumulator holds every sum of these products exactly
TYPES = {
    'weight': 'fixed<10,3,RND,SAT>',
    'bias': 'fixed<10,3,RND,SAT>',
    'accum': 'fixed<32,12>',
    'result': 'fixed<16,6,RND,SAT>',
}


def model_and_data(seed=9, samples=8):
    keras.utils.set_random_seed(seed)
    inp = keras.Input((N_IN,), name='x')
    hid = keras.layers.Dense(HIDDEN, activation='relu', name='hid')(inp)
    model = keras.Model(inp, keras.layers.Dense(N_OUT, name='out')(hid))
    rng = np.random.default_rng(seed)
    for layer in model.layers[1:]:
        layer.set_weights([np.round(rng.uniform(-1, 1, w.shape) * 128) / 128 for w in layer.get_weights()])
    x = np.round(rng.uniform(-1, 1, (samples, N_IN)) * 256) / 256
    y = np.round(rng.uniform(-1, 1, (samples, N_OUT)) * 64) / 64
    return model, x, y


def project(path, strategy, factors=(4, 2), trainable=True, frozen=(), optimizer=None):
    model = model_and_data()[0]
    if trainable:
        config = tcfg.config_from_keras_model(
            model, optimizer=optimizer or {'name': 'SGD', 'learning_rate': 0.25}, loss='mse', batch_size=2
        )
    else:
        import hls4ml

        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    config['Model'].update({'Precision': {'default': DEFAULT}, 'ReuseFactor': 1, 'Strategy': strategy})
    layers = config.setdefault('LayerName', {})
    for name, factor in zip(('hid', 'out'), factors):
        layers.setdefault(name, {})['ReuseFactor'] = factor
        layers[name].setdefault('Precision', {}).update(TYPES)  # the layer's own entries win over the model's
    for name in frozen:
        layers.setdefault(name, {})['Trainable'] = False
    return convert(model, config, path / 'prj')


def kernels(path, hls_model):
    hls_model.write()
    text = (path / 'prj' / 'firmware' / 'parameters.h').read_text()
    return [
        line.split('=')[1].split('<')[0].strip() for line in text.splitlines() if line.strip().startswith('using kernel =')
    ]


@pytest.mark.parametrize('factors', [(4, 2), (16, 12)], ids=['reuse up to the inputs', 'reuse above the inputs'])
def test_a_trained_dense_layer_takes_the_kernel_with_its_weights_in_ram(tmp_path, factors):
    names = kernels(tmp_path, project(tmp_path, 'Resource', factors))
    assert len(names) == 2 and all(name.startswith('nnet::DenseResourceRam_rf_') for name in names), names
    header = tmp_path / 'prj' / 'firmware' / 'nnet_utils' / 'nnet_dense_resource_ram.h'
    assert header.exists() and 'ROM' not in header.read_text().split('#include', 1)[1]


def test_what_is_not_trained_keeps_the_kernels_of_hls4ml(tmp_path):
    for name, hls_model in (
        ('frozen', project(tmp_path / 'frozen', 'Resource', frozen=('out',))),
        ('latency', project(tmp_path / 'latency', 'Latency')),
        ('inference', project(tmp_path / 'inference', 'Resource', trainable=False)),
    ):
        names = kernels(tmp_path / name, hls_model)
        ram = [found for found in names if 'Ram' in found]
        assert len(ram) == (1 if name == 'frozen' else 0), (name, names)  # frozen: the other layer is still trained


@pytest.mark.parametrize('factors', [(1, 1), (4, 2), (16, 12), (32, 12)])
def test_the_ram_kernel_gives_the_outputs_of_hls4ml(tmp_path, factors):
    """The forward pass of the training step is that of hls4ml's own Resource kernel, bit for bit."""
    compiler()
    _, x, y = model_and_data()
    (tmp_path / 'stock').mkdir()
    stock = project(tmp_path / 'stock', 'Resource', factors, trainable=False)
    stock.compile()
    expected = stock.predict(np.ascontiguousarray(x))
    (tmp_path / 'train').mkdir()
    outputs, _ = train_and_dump(
        tmp_path / 'train', project(tmp_path / 'train', 'Resource', factors), x, y, [(i, False) for i in range(len(x))], 2
    )
    assert np.array_equal(outputs, expected.reshape(outputs.shape))


def trained(path, strategy, optimizer=None):
    compiler()
    path.mkdir(parents=True)
    _, x, y = model_and_data()
    hls_model = project(path, strategy, optimizer=optimizer)
    order = [(i % 8, True) for i in range(16)]
    outputs, values = train_and_dump(path, hls_model, x, y, order, 2)
    assert {'w2', 'w4'} <= set(values)
    for name in list(values):  # the Resource strategy keeps the weights transposed: (n_out, n_in)
        if name.startswith('w'):
            n_out, n_in = (HIDDEN, N_IN) if name.startswith('w2') else (N_OUT, HIDDEN)
            array = values[name]
            values[name] = array.reshape(n_out, n_in).T if strategy == 'Resource' else array.reshape(n_in, n_out)
    return outputs, values


MOMENTUM = {'name': 'SGD', 'learning_rate': 0.125, 'momentum': 0.5}


@pytest.mark.parametrize('optimizer', [None, MOMENTUM], ids=['sgd', 'momentum'])
def test_training_with_resource_is_training_with_latency(tmp_path, optimizer):
    latency = trained(tmp_path / 'latency', 'Latency', optimizer)
    resource = trained(tmp_path / 'resource', 'Resource', optimizer)
    assert np.array_equal(latency[0], resource[0])
    assert set(latency[1]) == set(resource[1])
    for name, value in latency[1].items():
        assert np.array_equal(value, resource[1][name]), name
    moved = model_and_data()[0].layers[1].get_weights()[0]
    assert not np.array_equal(latency[1]['w2'], moved)  # the run did train
