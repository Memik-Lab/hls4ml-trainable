"""TOKDENSE-BWD-P: a Dense layer applied to every token of a (T, d) tensor trains like Keras (io_parallel).

hls4ml's ``ReplaceMultidimensionalDenseWithConv`` turns such a Dense layer into a pointwise Conv1D (the weights keep the
variable name of the original layer), so the Conv1D kernel serves it (an earlier version needed a one-line
hook in upstream's ``multi_dense.py`` to tell the replaced layer apart; reading the pointwise Conv1D needs none).
The tests are the Dense layer
as Keras defines it, on tokens: weights of shape (d_in, d_out), the same bias for every token.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

TOKENS, FEATURES = 6, 4


def _model(use_bias=True, activation='relu'):
    inp = keras.Input((TOKENS, FEATURES), name='x')
    h = keras.layers.Dense(5, activation=activation, use_bias=use_bias, name='tok1')(inp)
    h = keras.layers.Dense(3, use_bias=use_bias, name='tok2')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def test_a_dense_layer_on_tokens_is_served_by_the_conv1d_kernel(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    classes = {layer.name: layer.class_name for layer in hls_model.get_layers()}
    assert classes['tok1'] in ('Conv1D', 'PointwiseConv1D') and classes['tok2'] in ('Conv1D', 'PointwiseConv1D')
    plan = plan_backward(hls_model)
    assert [(step.layer.name, step.kind.name) for step in plan if step.layer.name in ('tok1', 'tok2')] == [
        ('tok2', 'conv1d'), ('tok1', 'conv1d')
    ]  # fmt: skip


def _train(tmp_path, model, io_type='io_parallel', edit=None):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, TOKENS * FEATURES)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (TOKENS * FEATURES, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type=io_type, edit=edit)
    result = bench.check('tokens', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    return result


@pytest.mark.parametrize('kwargs', [dict(), dict(use_bias=False), dict(activation=None)], ids=['bias', 'no_bias', 'linear'])
def test_a_token_network_trains_like_keras(tmp_path, kwargs):
    result = _train(tmp_path, _model(**kwargs))
    assert {'tok1/kernel', 'tok2/kernel', 'out/kernel'} <= set(result['tensors'])
    assert result['tensors']['tok1/kernel']['update'] > 1e-3


def test_a_token_network_with_the_resource_strategy_trains_like_keras(tmp_path):
    def resource(config):
        config['Model']['Strategy'] = 'Resource'

    result = _train(tmp_path, _model(), edit=resource)
    assert {'tok1/kernel', 'tok2/kernel'} <= set(result['tensors'])
