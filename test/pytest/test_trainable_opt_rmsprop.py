"""OPT-RMSPROP: RMSprop in Keras' form (epsilon inside the square root, optional momentum), against Keras."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_optimizers import assert_matches_keras
from trainable_utils import compiler

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import optimizer_types as otypes


@pytest.mark.parametrize('rho,momentum', [(0.9, 0.0), (0.99, 0.0), (0.9, 0.5), (0.8, 0.9)])
def test_eight_steps_equal_keras(tmp_path, rho, momentum):
    assert_matches_keras(tmp_path, 'RMSprop', {'learning_rate': 0.01, 'rho': rho, 'momentum': momentum}, steps=8)


@pytest.mark.parametrize('epsilon', [1e-7, 1e-3, 0.1])
def test_epsilon_is_added_inside_the_square_root_as_keras_does(tmp_path, epsilon):
    assert_matches_keras(tmp_path, 'RMSprop', {'learning_rate': 0.02, 'epsilon': epsilon}, steps=6, scale=0.2, seed=2)


def test_the_learning_rate_can_change_between_steps(tmp_path):
    rates = [0.02, 0.02, 0.01, 0.04, 0.005, 0.02]
    assert_matches_keras(tmp_path, 'RMSprop', {'learning_rate': 0.02, 'momentum': 0.5}, steps=6, rates=rates, seed=3)


def test_epsilon_inside_the_root_keeps_a_48_bit_second_moment_safe(tmp_path):
    # Adam (epsilon outside the root) needs 56 fractional bits in its second moment, or the step jumps by the
    # size of the weights. Here v + epsilon cannot vanish: for small gradients and a slow average
    # (1 - rho) g^2 is about 1e-9, below epsilon = 1e-7, so rounding it costs a fraction of a percent
    # of the update (narrow tier), not more.
    params = {'learning_rate': 0.01, 'rho': 0.999, 'epsilon': 1e-7}
    narrow_v = 'ap_fixed<48,16,AP_RND,AP_SAT>'
    assert_matches_keras(tmp_path, 'RMSprop', params, steps=4, scale=1e-3, seed=4, tier='narrow', v_t=narrow_v)


def test_the_rule_is_chosen_by_the_configuration():
    config = tcfg.OptimizerConfig('RMSprop', {k: v for k, v in tcfg.normalize_optimizer('RMSprop').items() if k != 'name'})
    assert otypes.rule_of(config) == 'rmsprop' and otypes.rule_cpp(config) == 'autograd::RmsProp'
    assert otypes.rule_header(config) == 'autograd/rmsprop.h'


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Dense(3, activation='relu', name='hid')(inp)))
    optimizer = {'name': 'RMSprop', 'learning_rate': 0.01, 'momentum': 0.5}
    return Bench(tmp_path_factory.mktemp('rmsprop'), model, x, y, optimizer, batch_size=4)


def test_a_network_trains_like_keras_with_rmsprop(bench):
    result = bench.check('rmsprop', tier='wide', epochs=6, seed=1)
    assert result['passed'], result['tensors']
