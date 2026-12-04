"""OPT-SGDM: SGD with momentum and the Nesterov option, in Keras' form, against keras.optimizers.SGD."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_optimizers import assert_matches_keras
from trainable_utils import compiler

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import optimizer_types as otypes


def _opt(**params):
    full = tcfg.normalize_optimizer({'name': 'SGD', **params})
    full.pop('name')
    return tcfg.OptimizerConfig('SGD', full)


@pytest.mark.parametrize('momentum,nesterov', [(0.9, False), (0.9, True), (0.5, False), (0.5, True)])
def test_eight_steps_equal_keras(tmp_path, momentum, nesterov):
    params = {'learning_rate': 0.05, 'momentum': momentum, 'nesterov': nesterov}
    assert_matches_keras(tmp_path, 'SGD', params, steps=8)


def test_the_learning_rate_can_change_between_steps(tmp_path):
    params = {'learning_rate': 0.05, 'momentum': 0.8, 'nesterov': True}
    assert_matches_keras(tmp_path, 'SGD', params, steps=6, rates=[0.05, 0.05, 0.025, 0.1, 0.0125, 0.05], seed=3)


def test_the_velocity_carries_over_between_steps(tmp_path):
    # one gradient, then none: the weights keep moving by momentum * velocity (Keras: w += m, m = momentum * m)
    from trainable_optimizers import firmware_steps, random_problem

    weights, bias, grads = random_problem(5, 1)
    zero = (np.zeros_like(grads[0][0]), np.zeros_like(grads[0][1]))
    start, end = firmware_steps(
        tmp_path, 'SGD', {'learning_rate': 0.1, 'momentum': 0.9}, weights, bias, [grads[0], zero, zero], [0.1] * 3
    )
    first = -0.1 * grads[0][0].ravel()
    expected = first * (1 + 0.9 + 0.81)
    # the hyper-parameters are held in a fixed-point type with 20 fractional bits here: 1e-6 relative at most
    np.testing.assert_allclose(end[: weights.size] - start[: weights.size], expected, rtol=1e-5, atol=1e-6)


def test_the_rule_is_chosen_by_the_configuration():
    assert otypes.rule_of(_opt()) == 'sgd'
    assert otypes.rule_of(_opt(momentum=0.9)) == 'sgdm'
    assert otypes.rule_cpp(_opt()) == 'autograd::Sgd'
    assert otypes.rule_cpp(_opt(momentum=0.9)) == 'autograd::Sgdm<false>'
    assert otypes.rule_cpp(_opt(momentum=0.9, nesterov=True)) == 'autograd::Sgdm<true>'
    assert otypes.rule_header(_opt(momentum=0.9)) == 'autograd/sgdm.h'
    assert otypes.rule_header(_opt()) == 'autograd/sgd.h'


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    optimizer = {'name': 'SGD', 'learning_rate': 0.05, 'momentum': 0.9, 'nesterov': True}
    return Bench(tmp_path_factory.mktemp('sgdm'), _model(), x, y, optimizer, batch_size=4)


def test_a_network_trains_like_keras_with_momentum(bench):
    result = bench.check('sgdm', tier='wide', epochs=6, seed=1)
    assert result['passed'], result['tensors']
