"""RESHAPE-BWD-P and -S: shape changes (Reshape, Flatten) leave the gradient as it is, in both io types."""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

LR = 0.0625


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(6, activation='relu', name='hid')(inp)
    shaped = keras.layers.Reshape((2, 3), name='shape')(hidden)
    flat = keras.layers.Flatten(name='flat')(shaped)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(flat))


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(2)
    rng = np.random.default_rng(2)
    teacher = rng.uniform(-1, 1, (4, 2))
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ teacher)
    model = _model()
    root = tmp_path_factory.mktemp('reshape')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': LR}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_layer_below_the_shape_changes_trains_like_keras(benches, io_type):
    result = benches[io_type].check(f'keras_{io_type}', tier='wide', epochs=5, seed=3)
    assert result['passed'], result['tensors']
    assert 'hid/kernel' in result['tensors']  # the gradient reached the layer below the Reshape and the Flatten


def test_io_stream_equals_io_parallel_bit_for_bit(benches):
    out_parallel = benches['io_parallel'].run('equal', epochs=4, seed=5)[1]
    out_stream = benches['io_stream'].run('equal', epochs=4, seed=5)[1]
    for path in sorted((out_parallel / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out_stream / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out_parallel / 'loss.txt', out_stream / 'loss.txt', shallow=False)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_shape_changes_have_no_step_and_no_gradient_array_of_their_own(tmp_path, io_type):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / io_type, io_type=io_type)
    plan = plan_backward(hls_model)
    assert [step.layer.name for step in plan] == ['out', 'hid_relu', 'hid']
    hls_model.write()
    top = (tmp_path / io_type / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'grad_shape' not in top and 'grad_flat' not in top
