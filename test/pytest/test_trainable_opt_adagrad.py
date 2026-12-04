"""OPT-ADAGRAD: Adagrad in Keras' form (initial accumulator value, epsilon inside the root), against keras Adagrad."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_optimizers import assert_matches_keras
from trainable_utils import compiler

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import optimizer_types as otypes


@pytest.mark.parametrize('initial', [0.1, 0.5, 0.01])
def test_eight_steps_equal_keras(tmp_path, initial):
    params = {'learning_rate': 0.05, 'initial_accumulator_value': initial}
    assert_matches_keras(tmp_path, 'Adagrad', params, steps=8)


@pytest.mark.parametrize('epsilon', [1e-7, 1e-3, 0.1])
def test_epsilon_is_added_inside_the_root_as_keras_does(tmp_path, epsilon):
    assert_matches_keras(tmp_path, 'Adagrad', {'learning_rate': 0.05, 'epsilon': epsilon}, steps=6, seed=2)


def test_the_accumulator_starts_at_the_initial_value(tmp_path):
    # the first step is lr g / sqrt(initial + g^2 + epsilon): with a large initial value it is a small step, whatever g
    from trainable_optimizers import firmware_steps, random_problem

    weights, bias, grads = random_problem(7, 1)
    start, end = firmware_steps(
        tmp_path, 'Adagrad', {'learning_rate': 0.1, 'initial_accumulator_value': 3.9}, weights, bias, grads, [0.1]
    )
    g = grads[0][0].ravel()
    step = start[: weights.size] - end[: weights.size]
    np.testing.assert_allclose(step, 0.1 * g / np.sqrt(3.9 + g**2 + 1e-7), rtol=1e-4, atol=1e-7)


def test_the_learning_rate_can_change_between_steps(tmp_path):
    rates = [0.05, 0.05, 0.025, 0.1, 0.0125, 0.05]
    assert_matches_keras(tmp_path, 'Adagrad', {'learning_rate': 0.05}, steps=6, rates=rates, seed=3)


def test_the_rule_is_chosen_by_the_configuration():
    config = tcfg.OptimizerConfig('Adagrad', {k: v for k, v in tcfg.normalize_optimizer('Adagrad').items() if k != 'name'})
    assert otypes.rule_of(config) == 'adagrad' and otypes.rule_cpp(config) == 'autograd::AdaGrad'
    assert otypes.rule_header(config) == 'autograd/adagrad.h'


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Dense(3, activation='relu', name='hid')(inp)))
    optimizer = {'name': 'Adagrad', 'learning_rate': 0.05, 'initial_accumulator_value': 0.1}
    return Bench(tmp_path_factory.mktemp('adagrad'), model, x, y, optimizer, batch_size=4)


def test_a_network_trains_like_keras_with_adagrad(bench):
    result = bench.check('adagrad', tier='wide', epochs=6, seed=1)
    assert result['passed'], result['tensors']
