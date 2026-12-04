"""OPT-ADADELTA: Adadelta in Keras' form, against keras.optimizers.Adadelta (the learning rate is pinned: Keras 0.001)."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_optimizers import assert_matches_keras
from trainable_utils import compiler

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import optimizer_types as otypes


@pytest.mark.parametrize('rho', [0.95, 0.9, 0.5])
def test_eight_steps_equal_keras(tmp_path, rho):
    # learning rate 1.0, the value of the paper: with Keras' default 0.001 the updates are a thousand times smaller
    assert_matches_keras(tmp_path, 'Adadelta', {'learning_rate': 1.0, 'rho': rho, 'epsilon': 1e-3}, steps=8)


@pytest.mark.parametrize('epsilon', [1e-7, 1e-3, 0.1])
def test_epsilon_is_added_inside_both_roots_as_keras_does(tmp_path, epsilon):
    assert_matches_keras(tmp_path, 'Adadelta', {'learning_rate': 1.0, 'epsilon': epsilon}, steps=6, seed=2)


def test_the_default_learning_rate_of_keras_is_what_the_config_says():
    assert tcfg.normalize_optimizer('Adadelta')['learning_rate'] == 0.001  # Keras 3, not the paper's 1.0
    assert keras.optimizers.Adadelta().get_config()['learning_rate'] == pytest.approx(0.001)


def test_the_learning_rate_can_change_between_steps(tmp_path):
    rates = [1.0, 1.0, 0.5, 2.0, 0.25, 1.0]
    assert_matches_keras(tmp_path, 'Adadelta', {'learning_rate': 1.0, 'epsilon': 1e-3}, steps=6, rates=rates, seed=3)


def test_the_rule_is_chosen_by_the_configuration():
    config = tcfg.OptimizerConfig('Adadelta', {k: v for k, v in tcfg.normalize_optimizer('Adadelta').items() if k != 'name'})
    assert otypes.rule_of(config) == 'adadelta' and otypes.rule_cpp(config) == 'autograd::AdaDelta'
    assert otypes.rule_header(config) == 'autograd/adadelta.h'


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Dense(3, activation='relu', name='hid')(inp)))
    optimizer = {'name': 'Adadelta', 'learning_rate': 1.0, 'rho': 0.9, 'epsilon': 1e-3}
    return Bench(tmp_path_factory.mktemp('adadelta'), model, x, y, optimizer, batch_size=4)


def test_a_network_trains_like_keras_with_adadelta(bench):
    result = bench.check('adadelta', tier='wide', epochs=6, seed=1)
    assert result['passed'], result['tensors']
