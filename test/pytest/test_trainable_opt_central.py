"""OPT-CENTRAL: one optimizer entry point for every weighted layer: the counts of weights and biases come from the config."""

import numpy as np
import pytest
from trainable_optimizers import assert_matches_keras, firmware_steps, random_problem

RULES = [
    ('SGD', {'learning_rate': 0.05}),
    ('SGD', {'learning_rate': 0.05, 'momentum': 0.9, 'nesterov': True}),
    ('Adam', {'learning_rate': 0.01}),
    ('RMSprop', {'learning_rate': 0.01, 'momentum': 0.5}),
    ('Adadelta', {'learning_rate': 1.0, 'epsilon': 1e-3}),
    ('Adagrad', {'learning_rate': 0.05}),
]
IDS = ['sgd', 'sgdm', 'adam', 'rmsprop', 'adadelta', 'adagrad']


@pytest.mark.parametrize('name, params', RULES, ids=IDS)
def test_a_layer_that_is_not_a_dense_one_gets_its_own_counts(tmp_path, name, params):
    # a normalization-like layer: 6 scales and 6 shifts, in a config whose n_in * n_out (4 * 3) says something else
    assert_matches_keras(tmp_path, name, params, steps=5, shape=(6,), n_weights=6, n_bias=6, seed=11)


@pytest.mark.parametrize('name, params', RULES, ids=IDS)
def test_a_convolution_like_layer_with_a_kernel_of_many_weights(tmp_path, name, params):
    # 3 x 3 x 2 x 4 weights (flattened, any order) and 4 biases: n_in and n_out of the config play no part
    weights, bias, grads = random_problem(12, 4, shape=(72,))
    bias, grads = bias[:4], [(gw, gb[:4]) for gw, gb in grads]
    start, end = firmware_steps(
        tmp_path, name, params, weights, bias, grads, [params['learning_rate']] * 4, n_weights=72, n_bias=4
    )
    assert start.size == end.size == 76 and np.abs(end - start).max() > 0  # every one of them moved
    assert (np.abs(end[:72] - start[:72]) > 0).all() and (np.abs(end[72:] - start[72:]) > 0).all()


def test_a_config_without_counts_means_a_dense_layer(tmp_path):
    assert_matches_keras(tmp_path, 'Adam', {'learning_rate': 0.01}, steps=4)  # n_in * n_out weights, n_out biases
