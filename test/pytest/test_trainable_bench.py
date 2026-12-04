"""TB-P: the generated training test bench (io_parallel): data, seeded shuffle, epoch and batch loop, loss, dumps."""

import subprocess

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import assert_close
from trainable_utils import compiler

LR = 0.0625
BATCH = 4
N_SAMPLES = 10  # two full batches per epoch; the last two samples of the order are not used (documented)


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)  # the initial weights are part of the experiment
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (N_SAMPLES, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    return Bench(tmp_path_factory.mktemp('bench'), _model(), x, y, {'name': 'SGD', 'learning_rate': LR}, batch_size=BATCH)


def test_training_equals_keras_fed_the_same_order(bench):
    stdout, out = bench.run('equal', epochs=6, seed=3)
    orders = bench.order(out)
    assert len(orders) == 6
    history = bench.oracle(orders)
    assert_close(bench.weights(out / 'weights_final'), history[-1], bench.start, tier='wide')
    assert_close(bench.weights(out / 'weights_epoch_2'), history[1], bench.start, tier='wide')


def test_the_loss_falls(bench):
    stdout, out = bench.run('falls', epochs=40, seed=1)
    losses = [float(line.split()[3]) for line in stdout.splitlines() if line.startswith('epoch')]
    assert len(losses) == 40
    assert losses[-1] < 0.5 * losses[0]
    assert [float(line.split()[1]) for line in (out / 'loss.txt').read_text().splitlines()] == pytest.approx(
        losses, abs=1e-9
    )


def test_the_initial_dump_is_the_keras_weights_and_no_epochs_change_nothing(bench):
    _, out = bench.run('zero', epochs=0)
    for directory in ('weights_initial', 'weights_final'):
        assert_close(bench.weights(out / directory), bench.start, bench.start, tier='wide')
        got = bench.weights(out / directory)
        for layer, tensors in bench.start.items():
            for name, array in tensors.items():
                np.testing.assert_allclose(got[layer][name], array, atol=1e-7)


def test_the_order_is_seeded_and_every_epoch_is_a_permutation(bench):
    _, first = bench.run('seed_a', epochs=3, seed=11)
    _, again = bench.run('seed_a_again', epochs=3, seed=11)
    _, other = bench.run('seed_b', epochs=3, seed=12)
    assert bench.order(first) == bench.order(again)
    assert bench.order(first) != bench.order(other)
    assert all(sorted(order) == list(range(N_SAMPLES)) for order in bench.order(first))
    assert len({tuple(order) for order in bench.order(first)}) > 1  # the epochs are shuffled differently


def test_without_shuffling_the_samples_come_in_file_order(bench):
    _, out = bench.run('sequential', epochs=2, shuffle=0)
    assert bench.order(out) == [list(range(N_SAMPLES))] * 2


def test_the_learning_rate_is_a_run_time_argument(bench):
    _, out = bench.run('lr', epochs=3, seed=2, lr=0.25)
    history = bench.oracle(bench.order(out), learning_rate=0.25)
    assert_close(bench.weights(out / 'weights_final'), history[-1], bench.start, tier='wide')
    _, default = bench.run('lr_default', epochs=3, seed=2)
    assert not np.allclose(
        bench.weights(default / 'weights_final')['out']['kernel'], bench.weights(out / 'weights_final')['out']['kernel']
    )


def test_with_train_off_the_weights_stay_and_the_loss_is_reported(bench):
    stdout, out = bench.run('frozen', epochs=2, train=0, shuffle=0)
    assert_close(bench.weights(out / 'weights_final'), bench.start, bench.start, tier='wide')
    losses = [float(line.split()[3]) for line in stdout.splitlines() if line.startswith('epoch')]
    assert losses[0] == pytest.approx(
        losses[1], abs=1e-9
    )  # nothing is learned and the same 8 samples are used, so both epochs have the same mean loss


def test_an_unknown_argument_is_an_error(bench):
    result = subprocess.run([str(bench.exe), 'epochz=3'], capture_output=True, text=True, cwd=bench.project)
    assert result.returncode != 0 and 'epochz' in result.stderr
