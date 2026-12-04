"""INF-WRITER-TOP-P: firmware/training/trainable_top.h, the forward chain, the loss and the backward walk of a project."""

import keras
import numpy as np
import pytest
from trainable_oracle import assert_close, train, weights_of
from trainable_utils import compiler, convert, run_cpp, training_driver  # noqa: F401

from hls4ml.trainable import config as tcfg

LR = 0.125


def _chain():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


def _branches():
    inp = keras.Input((4,), name='x')
    trunk = keras.layers.Dense(3, name='trunk')(inp)
    left = keras.layers.Dense(2, name='left')(trunk)
    right = keras.layers.Dense(2, name='right')(trunk)
    return keras.Model(inp, keras.layers.Add(name='sum')([left, right]))


def _write(tmp_path, model, batch_size=2):
    config = tcfg.config_from_keras_model(
        model, optimizer={'name': 'SGD', 'learning_rate': LR}, loss='mse', batch_size=batch_size
    )
    hls_model = convert(model, config, tmp_path / 'prj')
    hls_model.write()
    return hls_model, tmp_path / 'prj' / 'firmware'


def _run(tmp_path, hls_model, firmware, x, y, steps, batch_size, extra_flags=()):
    src = training_driver(hls_model, x, y, steps, batch_size)
    flags = ['-I', str(firmware), f'-DWEIGHTS_DIR="{firmware / "weights"}"', *extra_flags]
    losses, outputs, weights = [], [], {}
    for line in run_cpp(tmp_path, src, flags=flags).splitlines():
        name, value = line.split()
        if name == 'loss':
            losses.append(float(value))
        elif name == 'out':
            outputs.append(float(value))
        else:
            weights.setdefault(name, []).append(float(value))
    return losses, outputs, {name: np.array(v) for name, v in weights.items()}


def _as_keras(hls_model, firmware_weights, model):
    index = {layer.name: layer.index for layer in hls_model.get_layers()}
    return {
        layer.name: {
            'kernel': firmware_weights[f'w{index[layer.name]}'].reshape(layer.get_weights()[0].shape),
            'bias': firmware_weights[f'b{index[layer.name]}'],
        }
        for layer in model.layers
        if layer.get_weights()
    }


def _samples(seed, n, n_in=4, n_out=2):
    rng = np.random.default_rng(seed)
    return np.round(rng.uniform(-1, 1, (n, n_in)) * 256) / 256, rng.uniform(-1, 1, (n, n_out))


def test_training_a_batch_matches_keras(tmp_path):
    model = _chain()
    hls_model, firmware = _write(tmp_path, model, batch_size=2)
    x, y = _samples(0, 4)
    start = weights_of(model)
    _, _, weights = _run(tmp_path, hls_model, firmware, x, y, [(i, True) for i in range(4)], 2)
    want = train(model, x, y, [[0, 1], [2, 3]], 2, {'name': 'SGD', 'learning_rate': LR}, 'mse')
    assert_close(_as_keras(hls_model, weights, model), want, start, tier='wide')


def test_the_forward_pass_alone_reports_the_loss_and_changes_nothing(tmp_path):
    model = _chain()
    hls_model, firmware = _write(tmp_path, model, batch_size=2)
    x, y = _samples(1, 3)
    start = weights_of(model)
    losses, outputs, weights = _run(tmp_path, hls_model, firmware, x, y, [(i, False) for i in range(3)], 2)
    predicted = model.predict(x, verbose=0)
    np.testing.assert_allclose(np.array(outputs).reshape(3, 2), predicted, atol=1e-5)
    np.testing.assert_allclose(losses, ((y - predicted) ** 2).sum(axis=1), atol=1e-5)
    for name, tensors in _as_keras(hls_model, weights, model).items():
        for key, array in tensors.items():
            np.testing.assert_allclose(array, start[name][key], atol=1e-9)


def test_the_gradients_of_a_layer_with_two_consumers_are_summed(tmp_path):
    # the trunk feeds two Dense layers (left and right), whose outputs Add sums: the real Add kernel sends g to both
    model = _branches()
    hls_model, firmware = _write(tmp_path, model, batch_size=2)
    x, y = _samples(2, 4)
    start = weights_of(model)
    _, _, weights = _run(tmp_path, hls_model, firmware, x, y, [(i, True) for i in range(4)], 2)
    want = train(model, x, y, [[0, 1], [2, 3]], 2, {'name': 'SGD', 'learning_rate': LR}, 'mse')
    assert_close(_as_keras(hls_model, weights, model), want, start, tier='wide')
    top = (firmware / 'training' / 'trainable_top.h').read_text()
    assert top.count('dense_backpass') == 3  # the trunk's gradient is the sum of what left and right send down
    assert 'add_backpass' in top


def test_a_loss_without_a_kernel_is_refused_before_any_file_is_written(tmp_path, monkeypatch):
    # every configurable loss has a kernel now: take the registry entry away to see the check
    from hls4ml.trainable import loss_calls

    monkeypatch.delitem(loss_calls.LOSS_CALLS, 'mse')
    model = _chain()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    with pytest.raises(NotImplementedError, match='mse loss has no kernel'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware').exists()
