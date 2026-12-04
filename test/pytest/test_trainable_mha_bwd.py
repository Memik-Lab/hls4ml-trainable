"""MHA-BWD-P: backward through multi-head self-attention and the update of its four projections (io_parallel), against Keras.

The network is a Dense layer on every token (so that the gradient has to cross the attention: the input gradient is
dQ Wq^T + dK Wk^T + dV Wv^T), the attention, a flatten and a Dense layer: after training, the weights of all four layers
and the eight tensors of the attention (the key bias is not trained: its gradient is zero) are compared with Keras'.
The exponential of
the softmax is a table, so the comparison is at the table tier (5e-2 of the update) with the table of 16384 entries.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

TOKENS, FEATURES = 5, 6


def _model(heads=2, key_dim=3, value_dim=None, tokens=TOKENS, features=FEATURES):
    inp = keras.Input((tokens, features), name='x')
    h = keras.layers.Dense(features, name='first')(inp)
    h = keras.layers.MultiHeadAttention(num_heads=heads, key_dim=key_dim, value_dim=value_dim, name='mha')(h, h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def _table(config):
    config['LayerName']['mha']['ExpTableSize'] = 16384


def test_the_attention_is_in_the_plan(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('mha', 'multiheadattention'), ('first', 'conv1d')
    ]  # fmt: skip


def _train(tmp_path, model, io_type='io_parallel', optimizer=None, epochs=4, tokens=TOKENS, features=FEATURES):
    compiler()
    keras.utils.set_random_seed(0)
    mha = model.get_layer('mha')
    rng = np.random.default_rng(7)
    mha.set_weights([rng.uniform(-0.6, 0.6, w.shape) for w in mha.get_weights()])
    x = np.round(rng.uniform(-1, 1, (8, tokens * features)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (tokens * features, 2)) * 0.2))
    bench = Bench(
        tmp_path,
        model,
        x,
        y,
        optimizer or {'name': 'SGD', 'learning_rate': 2**-4},
        batch_size=4,
        edit=_table,
        io_type=io_type,
    )
    result = bench.check('mha', tier='table', epochs=epochs, seed=1)
    # the key bias is the one tensor that is not compared by its ratio: its gradient is zero (the softmax ignores it), so
    # SGD does not move it, and Adam moves Keras' copy by a step it makes from the rounding noise of a zero gradient
    tensors = {name: item for name, item in result['tensors'].items() if name != 'mha/key_bias'}
    assert all(item['ratio'] <= TIERS['table'] for item in tensors.values()), tensors
    assert result['tensors']['mha/key_bias']['error'] < 1e-4
    return result


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(),
        dict(heads=1, key_dim=4),
        dict(heads=3, key_dim=2, value_dim=4),
        dict(heads=2, key_dim=3, tokens=7, features=4),
    ],
    ids=['2_heads', '1_head', 'dk_ne_dv', 'T7_D4'],
)
def test_a_network_with_attention_trains_like_keras(tmp_path, kwargs):
    model = _model(**kwargs)
    result = _train(tmp_path, model, tokens=kwargs.get('tokens', TOKENS), features=kwargs.get('features', FEATURES))
    tensors = result['tensors']
    assert {f'mha/{name}' for name in ('query_kernel', 'key_kernel', 'value_kernel', 'output_kernel', 'output_bias')} <= set(
        tensors
    )
    assert all(
        tensors[f'mha/{name}']['update'] > 1e-4 for name in ('query_kernel', 'key_kernel', 'value_kernel', 'output_kernel')
    )
    assert tensors['first/kernel']['update'] > 1e-4  # the gradient crossed the attention


def test_the_key_bias_does_not_move_and_the_others_do(tmp_path):
    result = _train(tmp_path, _model())
    tensors = result['tensors']
    assert tensors['mha/key_bias']['update'] < 1e-6  # Keras' own gradient of it is zero up to rounding
    assert all(tensors[f'mha/{name}']['update'] > 1e-4 for name in ('query_bias', 'value_bias', 'output_bias'))
