"""INT-M1: the first slice composed: Dense + ReLU, MSE and cross-entropy, SGD and Adam, io_parallel, the held-out pass.

Each of the four combinations (loss x optimizer) is a small network trained by the generated test bench and compared with
Keras (wide tier for the regression, the table tier for the classifier, whose softmax is a table), and the held-out numbers
of the bench are compared with Keras' evaluation of the weights it dumped. The pieces have their own tests
(test_trainable_bench.py, test_trainable_opt_adam.py, test_trainable_softmax_bwd.py, test_trainable_heldout.py,
test_trainable_integration_m2.py); this file puts them in one place, as the integration tests of the later milestones do.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler

COMBINATIONS = {
    'mse_sgd': ('mse', {'name': 'SGD', 'learning_rate': 2**-4}, 'wide'),
    'mse_adam': ('mse', {'name': 'Adam', 'learning_rate': 0.01}, 'wide'),
    'cce_sgd': ('categorical_crossentropy', {'name': 'SGD', 'learning_rate': 2**-4}, 'table'),
    'cce_adam': ('categorical_crossentropy', {'name': 'Adam', 'learning_rate': 0.01}, 'table'),
}


def _model(loss):
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(5, activation='relu', name='hid')(inp)
    if loss == 'mse':
        return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(hidden)))


def _softmax_config(config):
    # as in INT-M2: a 65536-entry table keeps the forward probabilities within 3e-3 of Keras
    config['LayerName']['logits']['Precision']['result'] = 'fixed<28,4,RND,SAT>'
    config['LayerName']['probs']['table_size'] = 65536
    config['LayerName']['probs']['Precision'] = {'exp_table': 'fixed<28,2,RND,SAT>', 'inv_table': 'fixed<28,2,RND,SAT>'}


@pytest.fixture(scope='module', params=sorted(COMBINATIONS))
def combination(request, tmp_path_factory):
    compiler()
    loss, optimizer, tier = COMBINATIONS[request.param]
    keras.utils.set_random_seed(6)
    rng = np.random.default_rng(6)
    n_out = 2 if loss == 'mse' else 3
    teacher = rng.uniform(-1, 1, (4, n_out))
    x, hx = (np.round(rng.uniform(-1, 1, (n, 4)) * 256) / 256 for n in (16, 12))
    targets = (
        (lambda data: np.tanh(data @ teacher))
        if loss == 'mse'
        else (lambda data: np.eye(3)[np.argmax(data @ teacher, axis=1)])
    )
    bench = Bench(
        tmp_path_factory.mktemp(request.param),
        _model(loss),
        x,
        targets(x),
        optimizer,
        loss=loss,
        batch_size=4,
        edit=None if loss == 'mse' else _softmax_config,
        heldout=(hx, targets(hx)),
    )
    return request.param, loss, tier, bench


def test_the_network_trains_like_keras(combination):
    name, _, tier, bench = combination
    result = bench.check('keras', tier=tier, epochs=5, seed=2)
    assert result['passed'], (name, result['tensors'])
    assert result['max_ratio'] < TIERS[tier]
    assert {'hid/kernel', 'hid/bias'} <= set(result['tensors'])  # the gradient crossed the ReLU


def test_the_heldout_pass_agrees_with_keras_evaluating_the_dumped_weights(combination):
    name, loss, _, bench = combination
    _, out = bench.run('heldout', epochs=3, seed=2)
    lines = bench.heldout_lines(out)
    assert [epoch for epoch, _, _ in lines] == [0, 1, 2, 3]  # epoch 0: the converted weights, before any training
    for epoch, firmware_loss, firmware_accuracy in lines:
        want_loss, want_accuracy = bench.evaluate(out / ('weights_initial' if epoch == 0 else f'weights_epoch_{epoch}'))
        if loss == 'mse':
            assert firmware_loss == pytest.approx(want_loss, rel=1e-5, abs=1e-7), (name, epoch)
            assert firmware_accuracy == -1  # a regression has no accuracy
        else:
            assert firmware_loss == pytest.approx(want_loss, abs=0.06), (
                name,
                epoch,
            )  # the softmax is a table, its log a series
            assert firmware_accuracy == pytest.approx(want_accuracy, abs=1e-9), (name, epoch)


def test_the_heldout_loss_falls(combination):
    name, _, _, bench = combination
    _, out = bench.run('learns', epochs=15, seed=5)
    lines = bench.heldout_lines(out)
    assert lines[-1][1] < lines[0][1], (name, lines[0][1], lines[-1][1])
