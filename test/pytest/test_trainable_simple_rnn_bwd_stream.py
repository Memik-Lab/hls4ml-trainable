"""SIMPLERNN-BWD-S: a SimpleRNN layer in io_stream: the backward is the adapter twin of the array kernel, so a network
trained in io_stream equals the one trained in io_parallel bit for bit (upstream's stream ``simple_rnn_stack`` is the same
cell) and Keras at the table tier."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_simple_rnn_bwd import _model, _scale_weights, _tables, _train
from trainable_harness import Bench
from trainable_utils import compiler


@pytest.mark.parametrize('activation', ['tanh', 'relu'])
@pytest.mark.parametrize('return_sequences', [False, True], ids=['last_state', 'sequences'])
def test_a_network_with_a_simple_rnn_trains_like_keras_in_io_stream(tmp_path, activation, return_sequences):
    result = _train(tmp_path, _model(activation, return_sequences=return_sequences), activation, io_type='io_stream')
    assert {'rnn/kernel', 'rnn/recurrent_kernel', 'rnn/bias'} <= set(result['tensors'])


@pytest.mark.parametrize(
    'kwargs', [dict(), dict(return_sequences=True), dict(front=False)], ids=['last', 'sequences', 'bare']
)
def test_a_network_with_a_simple_rnn_trains_in_io_stream_bit_for_bit_like_io_parallel(tmp_path, kwargs):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model(**kwargs)
    _scale_weights(model)
    rng = np.random.default_rng(1)
    steps, features = model.input_shape[1:]
    x = np.round(rng.uniform(-1, 1, (8, steps * features)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (steps * features, 2)) * 0.2))
    out = {}
    for io_type in ('io_parallel', 'io_stream'):
        bench = Bench(
            tmp_path / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': 2**-4},
            batch_size=4,
            edit=_tables,
            io_type=io_type,
        )
        out[io_type] = bench.run('equal', epochs=3, seed=3)[1]
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)
