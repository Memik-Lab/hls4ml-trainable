"""BIDIR-BWD-P: backward through time of a Bidirectional layer (io_parallel), against Keras.

The layer is two recurrent layers, one on the sequence and one on the reversed sequence, with the outputs concatenated:
the backward pass is that of each cell (the GRU and LSTM kernels, which run upstream's own cell again) and the input
gradient the sum of the two. Keras is the oracle for networks with the layer returning the last states or every step, with
the cells of a kind or mixed, with and without a layer in front. hls4ml has no io_stream forward for Bidirectional and
refuses the layer there: a stream version needs a forward kernel first (a decision is open).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

STEPS, FEATURES, UNITS = 6, 4, 5


def _cell(kind, go_backwards=False, **kwargs):
    layer = keras.layers.LSTM if kind == 'lstm' else keras.layers.GRU
    return layer(UNITS, go_backwards=go_backwards, **kwargs)


def _model(forward='lstm', backward=None, return_sequences=False, front=True, **kwargs):
    inp = keras.Input((STEPS, FEATURES), name='x')
    h = keras.layers.Dense(FEATURES, name='front')(inp) if front else inp
    backward = backward or forward
    h = keras.layers.Bidirectional(
        _cell(forward, return_sequences=return_sequences),
        backward_layer=_cell(backward, go_backwards=True, return_sequences=return_sequences),
        name='rnn',
        **kwargs,
    )(h)
    if return_sequences:
        h = keras.layers.Flatten(name='flat')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _tables(config):
    config['LayerName']['rnn']['TableSize'] = 16384
    config['LayerName']['rnn']['Precision']['table'] = 'fixed<40,8,RND,SAT>'


def _scale_weights(model, seed=7):
    rnn = model.get_layer('rnn')
    rng = np.random.default_rng(seed)
    rnn.set_weights([rng.uniform(-0.9, 0.9, w.shape) for w in rnn.get_weights()])


def test_a_bidirectional_layer_is_in_the_plan(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'),
        ('rnn', 'bidirectional'),
        ('front', 'conv1d'),
    ]


def _train(tmp_path, model, io_type='io_parallel', optimizer=None, epochs=4):
    compiler()
    keras.utils.set_random_seed(0)
    _scale_weights(model)
    rng = np.random.default_rng(1)
    steps, features = model.input_shape[1:]
    x = np.round(rng.uniform(-1, 1, (8, steps * features)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (steps * features, 2)) * 0.2))
    bench = Bench(
        tmp_path,
        model,
        x,
        y,
        optimizer or {'name': 'SGD', 'learning_rate': 2**-4},
        batch_size=4,
        edit=_tables,
        io_type=io_type,
    )
    result = bench.check('bidirectional', tier='table', epochs=epochs, seed=1)
    assert result['passed'], {name: item for name, item in result['tensors'].items() if item['ratio'] > TIERS['table']}
    return result


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(),
        dict(return_sequences=True),
        dict(forward='gru'),
        dict(forward='gru', return_sequences=True),
        dict(forward='gru', backward='lstm'),
        dict(front=False),
    ],
    ids=['lstm_last', 'lstm_sequences', 'gru_last', 'gru_sequences', 'mixed', 'no_layer_in_front'],
)
def test_a_network_with_a_bidirectional_layer_trains_like_keras(tmp_path, kwargs):
    result = _train(tmp_path, _model(**kwargs))
    tensors = result['tensors']
    names = {'rnn/forward_kernel', 'rnn/backward_kernel', 'rnn/forward_recurrent_kernel', 'rnn/backward_recurrent_kernel'}
    assert names <= set(tensors)
    assert all(tensors[name]['update'] > 1e-4 for name in names)
    if kwargs.get('front', True):
        assert tensors['front/kernel']['update'] > 1e-4  # the gradient crossed both directions


def test_io_stream_is_refused_by_hls4ml_itself(tmp_path):
    """hls4ml's backend does not take Bidirectional in io_stream (its kernel has arrays only): no forward to train."""
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    with pytest.raises(NotImplementedError, match='io_stream'):
        convert(model, config, tmp_path / 'prj', io_type='io_stream')


def test_the_resource_strategy_is_refused(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    config['Model']['Strategy'] = 'Resource'
    graph = convert(model, config, tmp_path / 'prj')
    with pytest.raises(BackwardSupportError, match='latency strategy'):
        graph.write()
