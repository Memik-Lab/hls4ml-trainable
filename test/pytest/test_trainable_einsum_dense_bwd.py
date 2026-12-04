"""EINSUM-BWD-P: EinsumDense backward and the update of its kernel and bias, against Keras.

hls4ml lays the layer out as transposes around Dense kernels, with a kernel of its own layout and a bias that is one value
for every element of the output: the tests read both back into Keras' form (``trainable_harness.einsum_dense_weights``) and
compare with Keras trained on the same batches. The elements of the bias that stand for one Keras parameter move together (a
bias shared by the tokens is one parameter, a bias per token is as many). A layer in front of the EinsumDense receives its
input gradient through the transposes.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

TOKENS, FEATURES = 6, 4


def _model(equation, output_shape, bias_axes, flat=False, front=True):
    inp = keras.Input((TOKENS * FEATURES,) if flat else (TOKENS, FEATURES), name='x')
    h = keras.layers.Dense(inp.shape[-1], name='front')(inp) if front else inp
    h = keras.layers.EinsumDense(equation, output_shape=output_shape, bias_axes=bias_axes, name='ein')(h)
    return keras.Model(
        inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h) if len(h.shape) > 2 else h)
    )


# name -> model builder
MODELS = {
    'token_dense': lambda: _model('abc,cd->abd', (TOKENS, 5), 'd'),  # a bias shared by the tokens
    'no_bias': lambda: _model('abc,cd->abd', (TOKENS, 5), None),
    'heads': lambda: _model('abc,cde->abde', (TOKENS, 2, 3), 'de'),
    'kernel_per_token': lambda: _model('abc,bcd->abd', (TOKENS, 5), 'bd'),  # I = tokens slices, a bias of its own for each
    'kernel_transposed': lambda: _model('abc,dc->abd', (TOKENS, 5), 'd'),
    'flat': lambda: _model('ab,bc->ac', (5,), 'c', flat=True),
    'on_the_input': lambda: _model('abc,cd->abd', (TOKENS, 5), 'd', front=False),
}


def data(name):
    flat = name == 'flat'
    rng = np.random.default_rng(0)
    features = TOKENS * FEATURES
    x = np.round(rng.uniform(-1, 1, (8, features)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (features, 2)) * 0.2)) if not flat else np.tanh(
        x @ (rng.uniform(-1, 1, (features, 2)) * 0.2)
    )


@pytest.mark.parametrize('name', ['token_dense', 'heads'])
def test_an_einsum_dense_layer_is_in_the_plan(tmp_path, name):
    model = MODELS[name]()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    kinds = {step.layer.name: step.kind.name for step in plan}
    assert kinds['ein'] == 'einsum_dense' and {'front', 'out'} <= set(kinds)


def test_distributed_arithmetic_is_refused():
    """The strategy turns the weights into constants of the generated logic (hls4ml needs the alkaid package for it)."""
    from types import SimpleNamespace

    from hls4ml.trainable.kinds import UnsupportedLayer
    from hls4ml.trainable.layers.einsum import EinsumDenseKind

    layer = SimpleNamespace(get_attr=lambda key, default=None: 'distributed_arithmetic' if key == 'strategy' else default)
    with pytest.raises(UnsupportedLayer, match='distributed arithmetic'):
        EinsumDenseKind().check(layer)


@pytest.mark.parametrize('name', list(MODELS))
def test_a_model_with_einsum_dense_trains_like_keras(tmp_path, name):
    compiler()
    keras.utils.set_random_seed(0)
    x, y = data(name)
    bench = Bench(tmp_path, MODELS[name](), x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4)
    result = bench.check(name, tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['ein/kernel']['update'] > 1e-3
    if name not in ('no_bias', 'on_the_input'):
        assert result['tensors']['front/kernel']['update'] > 1e-3  # the gradient crossed the transposes
    if name != 'no_bias':
        assert result['tensors']['ein/bias']['update'] > 1e-4


def test_adam_trains_the_shared_bias_like_keras(tmp_path):
    compiler()
    keras.utils.set_random_seed(0)
    x, y = data('token_dense')
    bench = Bench(tmp_path, MODELS['token_dense'](), x, y, {'name': 'Adam', 'learning_rate': 2**-6}, batch_size=4)
    result = bench.check('adam', tier='narrow', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['ein/bias']['update'] > 1e-4
