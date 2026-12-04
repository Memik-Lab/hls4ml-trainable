"""TB-HELDOUT: the held-out pass of the test bench: forward only, loss and accuracy per epoch, against Keras evaluate."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler

LR = 0.0625


def _regression_model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


def _classifier_model():
    inp = keras.Input((4,), name='x')
    logits = keras.layers.Dense(3, name='logits')(keras.layers.Dense(5, activation='relu', name='hid')(inp))
    return keras.Model(inp, keras.layers.Softmax(name='probs')(logits))


def _softmax_config(config):
    config['LayerName']['logits']['Precision']['result'] = 'fixed<24,4,RND,SAT>'
    config['LayerName']['probs']['table_size'] = 16384


def _quantized(rng, n):
    return np.round(rng.uniform(-1, 1, (n, 4)) * 256) / 256


@pytest.fixture(scope='module')
def regression(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    teacher = rng.uniform(-1, 1, (4, 2))
    x, hx = _quantized(rng, 8), _quantized(rng, 6)
    return Bench(
        tmp_path_factory.mktemp('heldout_regression'),
        _regression_model(),
        x,
        np.tanh(x @ teacher),
        {'name': 'SGD', 'learning_rate': LR},
        batch_size=4,
        heldout=(hx, np.tanh(hx @ teacher)),
    )


@pytest.fixture(scope='module')
def classifier(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(1)
    rng = np.random.default_rng(1)
    teacher = rng.uniform(-1, 1, (4, 3))
    x, hx = _quantized(rng, 16), _quantized(rng, 24)
    labels = lambda data: np.eye(3)[np.argmax(data @ teacher, axis=1)]  # noqa: E731
    return Bench(
        tmp_path_factory.mktemp('heldout_classifier'),
        _classifier_model(),
        x,
        labels(x),
        {'name': 'SGD', 'learning_rate': LR},
        loss='categorical_crossentropy',
        batch_size=4,
        edit=_softmax_config,
        heldout=(hx, labels(hx)),
    )


def test_the_heldout_loss_equals_keras_evaluate_on_the_dumped_weights(regression):
    _, out = regression.run('regression', epochs=3, seed=2)
    lines = regression.heldout_lines(out)
    assert [epoch for epoch, _, _ in lines] == [0, 1, 2, 3]  # epoch 0 is the converted weights, before any training
    for epoch, loss, accuracy in lines:
        directory = out / ('weights_initial' if epoch == 0 else f'weights_epoch_{epoch}')
        want, _ = regression.evaluate(directory)
        assert loss == pytest.approx(want, rel=1e-5, abs=1e-7)
        assert accuracy == -1  # a regression has no accuracy


def test_the_heldout_loss_is_not_the_training_loss(regression):
    stdout, out = regression.run('disjoint', epochs=2, seed=3)
    training = [float(line.split()[3]) for line in stdout.splitlines() if line.startswith('epoch')]
    heldout = [loss for epoch, loss, _ in regression.heldout_lines(out) if epoch > 0]
    assert all(abs(a - b) > 1e-4 for a, b in zip(training, heldout))  # different data


def test_a_classifiers_accuracy_equals_keras_on_the_dumped_weights(classifier):
    _, out = classifier.run('classifier', epochs=4, seed=2)
    for epoch, loss, accuracy in classifier.heldout_lines(out):
        directory = out / ('weights_initial' if epoch == 0 else f'weights_epoch_{epoch}')
        want_loss, want_accuracy = classifier.evaluate(directory)
        assert accuracy == pytest.approx(want_accuracy, abs=1e-9)  # printed with 10 decimals
        # the firmware's softmax is a table (16384 entries) and its log a series: the loss agrees to the table tier
        assert loss == pytest.approx(want_loss, abs=0.06)


def test_the_heldout_pass_changes_nothing_in_the_training(regression):
    _, with_heldout = regression.run('with_heldout', epochs=3, seed=5)
    _, without = regression.run('without_heldout', epochs=3, seed=5, heldout=0)
    for name in ('w2.txt', 'b2.txt', 'w4.txt', 'b4.txt'):
        assert (with_heldout / 'weights_final' / name).read_bytes() == (without / 'weights_final' / name).read_bytes()
    assert (with_heldout / 'loss.txt').read_text() == (without / 'loss.txt').read_text()
    assert not (without / 'heldout.txt').exists()


def test_with_train_off_the_heldout_numbers_do_not_move(regression):
    _, out = regression.run('frozen_heldout', epochs=3, seed=5, train=0)
    losses = [loss for _, loss, _ in regression.heldout_lines(out)]
    assert losses == pytest.approx([losses[0]] * 4, abs=1e-12)


def test_the_progress_table_goes_to_stderr_with_the_heldout_columns(classifier):
    _, out = classifier.run('table', epochs=2, seed=1)
    table = classifier.last.stderr
    assert 'Heldout loss' in table and 'Accuracy' in table
    rows = [line for line in table.splitlines() if line.startswith('| ') and 'Epoch' not in line]
    assert len(rows) == 2
    lines = classifier.heldout_lines(out)
    assert f'{lines[1][1]:.6f}' in rows[0] and f'{lines[1][2]:.4f}' in rows[0]


def test_a_malformed_heldout_file_is_refused(regression, tmp_path):
    import shutil
    import subprocess

    data = tmp_path / 'data'
    shutil.copytree(regression.project / 'tb_data', data)
    (data / 'heldout_x.dat').write_text('1 2 3\n')
    result = subprocess.run(
        [str(regression.exe), f'data={data}', f'out={tmp_path / "out"}', 'epochs=1'],
        capture_output=True,
        text=True,
        cwd=regression.project,
    )
    assert result.returncode != 0 and 'heldout_x.dat' in result.stderr
