"""INT-M6: sequence models in both io types: a pre-LN transformer encoder block, a GRU and an LSTM classifier-style network.

The transformer is a pre-LN design, tested here as a whole: a per-token embedding (a Dense
layer on every token, which upstream turns into a pointwise Conv1D), a block ``x + MHA(LN(x))`` then ``x + FFN(LN(x))`` with
the feed-forward network Dense, activation (ReLU, or GELU), Dense (the residual skips fan the gradient out, and the Add
kernel sums it back), global average pooling over the tokens and a Dense output. Trained with SGD on mean squared error:
against Keras at the table tier (the exponential of the attention and the activation of a recurrent layer are tables; the
normalization is exact), bit for bit between io_parallel and io_stream, every kind of backward kernel of the model is called,
and the held-out loss falls. The two recurrent models (a GRU returning every step and an LSTM returning the last state, each
behind a per-token Dense layer) are trained the same way.
"""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler

LEARNING_RATE = 2**-5
TOKENS, WIDTH, FEATURES = 6, 8, 4


def _data(rng, n, steps=TOKENS):
    x = np.round(rng.uniform(-1, 1, (n, steps * FEATURES)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (steps * FEATURES, 3)) * 0.2))


def _transformer(activation='relu'):
    inp = keras.Input((TOKENS, FEATURES), name='x')
    tokens = keras.layers.Dense(WIDTH, name='embed')(inp)
    normed = keras.layers.LayerNormalization(name='ln1')(tokens)
    attended = keras.layers.MultiHeadAttention(num_heads=2, key_dim=4, name='mha')(normed, normed)
    x1 = keras.layers.Add(name='res1')([tokens, attended])
    h = keras.layers.LayerNormalization(name='ln2')(x1)
    h = keras.layers.Dense(2 * WIDTH, activation=activation, name='ff1')(h)
    x2 = keras.layers.Add(name='res2')([x1, keras.layers.Dense(WIDTH, name='ff2')(h)])
    pooled = keras.layers.GlobalAveragePooling1D(name='gap')(x2)
    return keras.Model(inp, keras.layers.Dense(3, name='out')(pooled))


def _recurrent(kind):
    inp = keras.Input((TOKENS, FEATURES), name='x')
    h = keras.layers.Dense(FEATURES, name='embed')(inp)
    if kind == 'gru':
        h = keras.layers.Flatten(name='flat')(keras.layers.GRU(5, return_sequences=True, name='rnn')(h))
    else:
        h = keras.layers.LSTM(5, name='rnn')(h)
    return keras.Model(inp, keras.layers.Dense(3, name='out')(h))


def _table(config):
    # the exponential of the attention (a table of 65536 entries: the error against Keras scales with the bin, 20 % of an
    # update for the query kernel at 16384, below 1 % at 65536) and the activations of the recurrent layers (wide values)
    if 'mha' in config['LayerName']:
        config['LayerName']['mha']['ExpTableSize'] = 65536
    if 'rnn' in config['LayerName']:
        config['LayerName']['rnn']['TableSize'] = 16384
        config['LayerName']['rnn']['Precision']['table'] = 'fixed<40,8,RND,SAT>'
    for name in ('ff1',):
        if name in config['LayerName']:
            config['LayerName'][name]['TableSize'] = 16384


def _bench(root, factory, io_type):
    keras.utils.set_random_seed(13)  # the model is built after the seed: both io types start from the same weights
    model = factory()
    rng = np.random.default_rng(13)
    for layer in model.layers:
        if type(layer).__name__ in ('MultiHeadAttention', 'GRU', 'LSTM'):
            layer.set_weights([rng.uniform(-0.6, 0.6, w.shape) for w in layer.get_weights()])
    x, y = _data(rng, 24)
    return Bench(
        root, model, x, y, {'name': 'SGD', 'learning_rate': LEARNING_RATE}, batch_size=4, heldout=_data(rng, 12),
        edit=_table, io_type=io_type,
    )  # fmt: skip


MODELS = {
    'transformer': _transformer,
    'transformer_gelu': lambda: _transformer('gelu'),
    'gru': lambda: _recurrent('gru'),
    'lstm': lambda: _recurrent('lstm'),
}
KERNELS = {
    'transformer': (
        'conv1d_backpass',
        'layernormalization_backpass',
        'multiheadattention_backpass',
        'add_backpass',
        'dense_backpass',
        'relu_backpass',
        'gap1d_backpass',
    ),
    'transformer_gelu': (
        'conv1d_backpass',
        'layernormalization_backpass',
        'multiheadattention_backpass',
        'gelu_backpass',
        'gap1d_backpass',
    ),
    'gru': ('conv1d_backpass', 'gru_backpass', 'dense_backpass'),
    'lstm': ('conv1d_backpass', 'lstm_backpass', 'dense_backpass'),
}


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    root = tmp_path_factory.mktemp('m6')
    return {
        (name, io_type): _bench(root / name / io_type, MODELS[name], io_type)
        for name in MODELS
        for io_type in ('io_parallel', 'io_stream')
    }


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('name', sorted(MODELS))
def test_the_sequence_model_trains_like_keras_in_both_io_types(benches, name, io_type):
    result = benches[(name, io_type)].check(f'keras_{name}_{io_type}', tier='table', epochs=4, seed=3)
    bad = {tensor: item for tensor, item in result['tensors'].items() if item['ratio'] > TIERS['table']}
    assert result['passed'], bad
    assert all(item['update'] > 0 for tensor, item in result['tensors'].items() if not tensor.endswith('key_bias'))


@pytest.mark.parametrize('name', sorted(MODELS))
def test_the_training_step_calls_every_kind_of_backward_kernel(benches, name):
    for io_type, suffix in (('io_parallel', ''), ('io_stream', '_stream')):
        top = (benches[(name, io_type)].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
        for kernel in KERNELS[name]:
            assert f'nnet::{kernel}{suffix}<' in top, (io_type, kernel)


@pytest.mark.parametrize('name', sorted(MODELS))
def test_io_stream_equals_io_parallel_bit_for_bit(benches, name):
    out = {io_type: benches[(name, io_type)].run('equal', epochs=3, seed=3)[1] for io_type in ('io_parallel', 'io_stream')}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    for file in ('loss.txt', 'heldout.txt', 'order.txt'):
        assert filecmp.cmp(out['io_parallel'] / file, out['io_stream'] / file, shallow=False), file


@pytest.mark.parametrize('name', sorted(MODELS))
def test_the_sequence_model_learns(benches, name):
    _, out = benches[(name, 'io_parallel')].run('learns', epochs=15, seed=5)
    lines = benches[(name, 'io_parallel')].heldout_lines(out)
    assert lines[-1][1] < 0.9 * lines[0][1], (name, lines[0][1], lines[-1][1])  # the held-out loss falls
