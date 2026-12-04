"""INT-M4: a residual network (ResNet-8 style, small) in both io types.

ZeroPadding2D and a valid 3x3 convolution, an identity residual block (same-padded convolutions), a down-sampling block
(stride 2, with a 1x1 strided convolution on the skip path), BatchNormalization after every convolution, average pooling
and a Dense layer, trained with SGD on mean squared error. Against Keras in double precision (the normalization layers are
compared with a Keras model whose layers hold the folded scale and bias, see trainable_references.py), bit for bit between
io_parallel and io_stream, and the held-out loss falls.
"""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_references import fold_batch_normalization
from trainable_utils import compiler

SIDE = 8
# a power of two: the learning rate is held in a fixed-point type, and a rate that is not exact would add its rounding to the
# comparison with Keras (the optimizers have their own tests, test_trainable_opt_*.py and INT-M2)
LEARNING_RATE = 2**-5
CONVOLUTIONS = ['conv_in', 'a1', 'a2', 'b1', 'b2', 'skip']


def _conv_bn(h, filters, size, name, strides=1, padding='same', relu=True):
    h = keras.layers.Conv2D(filters, size, strides=strides, padding=padding, name=name)(h)
    h = keras.layers.BatchNormalization(name=f'{name}_bn')(h)
    return keras.layers.Activation('relu', name=f'{name}_relu')(h) if relu else h


def _model():
    inp = keras.Input((SIDE, SIDE, 1), name='x')
    h = keras.layers.ZeroPadding2D(1, name='pad')(inp)
    h = _conv_bn(h, 4, 3, 'conv_in', padding='valid')  # 8x8x4
    # identity block
    branch = _conv_bn(h, 4, 3, 'a1')
    branch = _conv_bn(branch, 4, 3, 'a2', relu=False)
    h = keras.layers.Activation('relu', name='add_a_relu')(keras.layers.Add(name='add_a')([h, branch]))
    # down-sampling block: stride 2 on the main path and a strided 1x1 convolution on the skip path
    branch = _conv_bn(h, 8, 3, 'b1', strides=2)  # 4x4x8
    branch = _conv_bn(branch, 8, 3, 'b2', relu=False)
    skip = _conv_bn(h, 8, 1, 'skip', strides=2, relu=False)
    h = keras.layers.Activation('relu', name='add_b_relu')(keras.layers.Add(name='add_b')([skip, branch]))
    h = keras.layers.AveragePooling2D(2, name='pool')(h)  # 2x2x8
    return keras.Model(inp, keras.layers.Dense(3, name='out')(keras.layers.Flatten(name='flat')(h)))


def _images(rng, n):
    """Three classes: a bright blob in the top-left, the top-right or the bottom half, on noise; one-hot targets."""
    labels = rng.integers(0, 3, n)
    images = rng.uniform(0, 0.3, (n, SIDE, SIDE))
    half = SIDE // 2
    for image, label in zip(images, labels):
        if label == 0:
            image[:half, :half] += 0.7
        elif label == 1:
            image[:half, half:] += 0.7
        else:
            image[half:, :] += 0.7
    return np.round(images.reshape(n, -1) * 256) / 256, np.eye(3)[labels]


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(11)
    rng = np.random.default_rng(11)
    x, y = _images(rng, 24)
    heldout = _images(rng, 12)
    model = _model()
    reference = fold_batch_normalization(
        model, seed=4
    )  # sets the statistics of `model` too: both start from the same function
    root = tmp_path_factory.mktemp('m4')
    return {
        io_type: Bench(
            root / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': LEARNING_RATE},
            batch_size=4,
            heldout=heldout,
            io_type=io_type,
            reference=reference,
        )
        for io_type in ('io_parallel', 'io_stream')
    }


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_residual_network_trains_like_keras_in_both_io_types(benches, io_type):
    result = benches[io_type].check(f'keras_{io_type}', tier='wide', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['max_ratio'] < TIERS['wide']
    trained = {name.split('/')[0] for name in result['tensors']}
    # the gradient crossed every kind of layer of the network: all of them trained, scale and bias included
    assert trained == {*CONVOLUTIONS, *(f'{name}_bn' for name in CONVOLUTIONS), 'out'}
    assert all(item['update'] > 0 for item in result['tensors'].values())


def test_the_training_step_calls_every_kind_of_backward_kernel(benches):
    for io_type, suffix in (('io_parallel', ''), ('io_stream', '_stream')):
        top = (benches[io_type].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
        for kernel in ('dense_backpass', 'conv2d_backpass', 'batchnorm_backpass', 'relu_backpass', 'add_backpass'):
            assert f'nnet::{kernel}{suffix}<' in top, (io_type, kernel)
        assert f'nnet::avgpool2d_backpass{suffix}<' in top


def test_io_stream_equals_io_parallel_bit_for_bit(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    for name in ('loss.txt', 'heldout.txt', 'order.txt'):
        assert filecmp.cmp(out['io_parallel'] / name, out['io_stream'] / name, shallow=False), name


def test_the_residual_network_learns(benches):
    _, out = benches['io_parallel'].run('learns', epochs=15, seed=5)
    lines = benches['io_parallel'].heldout_lines(out)
    assert lines[-1][1] < 0.9 * lines[0][1]  # the held-out loss falls
