"""Layers without a bias (use_bias=False, as the convolutions before a normalization layer): the firmware must not train one.

hls4ml gives such a layer a bias of zeros in a one-bit unsigned type; updating that "bias" would wrap around, and the model
would no longer be the Keras model. The kernels do not form the gradient of a bias the layer does not have.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_references import fold_batch_normalization
from trainable_utils import compiler

LEARNING_RATE = 2**-5  # a power of two: exact in the fixed-point type of the learning rate


def _mlp():
    inp = keras.Input((6,), name='x')
    h = keras.layers.Dense(5, activation='relu', use_bias=False, name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, use_bias=False, name='out')(h))


def _cnn():
    inp = keras.Input((6, 6, 2), name='x')
    h = keras.layers.Conv2D(3, 3, use_bias=False, name='conv')(inp)
    h = keras.layers.BatchNormalization(name='bn')(h)
    h = keras.layers.Activation('relu', name='act')(h)
    h = keras.layers.GlobalAveragePooling2D(name='gap')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


@pytest.fixture(scope='module', params=['io_parallel', 'io_stream'])
def io_type(request):
    compiler()
    return request.param


def _check(tmp_path, model, size, io_type, reference=None):
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, size)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (size, 2)) * 0.3))
    bench = Bench(
        tmp_path,
        model,
        x,
        y,
        {'name': 'SGD', 'learning_rate': LEARNING_RATE},
        batch_size=4,
        io_type=io_type,
        reference=reference,
    )
    return bench.check('no_bias', tier='wide', epochs=4, seed=1)


def test_dense_layers_without_a_bias_train_like_keras(tmp_path, io_type):
    keras.utils.set_random_seed(2)
    result = _check(tmp_path, _mlp(), 6, io_type)
    assert result['passed'], result['tensors']
    assert set(result['tensors']) == {'hid/kernel', 'out/kernel'}  # nothing to compare for a bias that does not exist
    assert all(item['update'] > 1e-3 for item in result['tensors'].values())


def test_a_convolution_without_a_bias_before_a_normalization_layer_trains_like_keras(tmp_path, io_type):
    keras.utils.set_random_seed(3)
    model = _cnn()
    result = _check(tmp_path, model, 6 * 6 * 2, io_type, reference=fold_batch_normalization(model, seed=1))
    assert result['passed'], result['tensors']
    assert 'conv/bias' not in result['tensors'] and {'conv/kernel', 'bn/kernel', 'out/bias'} <= set(result['tensors'])


def test_a_large_step_does_not_wrap_the_zero_bias_around(tmp_path, io_type):
    # the missing bias is a one-bit unsigned zero: an update of magnitude 1 or more would turn it into 1 if it were applied
    keras.utils.set_random_seed(4)
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, keras.layers.Dense(2, use_bias=False, name='out')(inp))
    rng = np.random.default_rng(1)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = rng.uniform(-1, 1, (8, 2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 3.0}, batch_size=4, io_type=io_type)
    stdout, out = bench.run('large', epochs=1, seed=1)
    result = bench.check('large_keras', tier='wide', epochs=1, seed=1)
    assert result['passed'], result['tensors']
    bias_file = next(path for path in (out / 'weights_final').iterdir() if path.name.startswith('b'))
    assert {float(v) for v in bias_file.read_text().split(',')} == {0.0}
