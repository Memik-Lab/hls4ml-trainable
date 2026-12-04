"""INT-M5: a depthwise-separable network (MLPerf Tiny DS-CNN / MobileNet style, small) in both io types.

A strided 3x3 convolution and two depthwise-separable blocks (3x3 depthwise convolution, 1x1 pointwise convolution, each
followed by BatchNormalization and ReLU; the second depthwise convolution has stride 2), global average pooling and a Dense
layer. No convolution has a bias, as in MobileNet and the DS-CNN. Trained with SGD on mean squared error: against Keras in
double precision (the normalization layers are compared with a Keras model that holds the folded scale and bias, see
trainable_references.py), bit for bit between io_parallel and io_stream, and the held-out loss falls. A MobileNet-style
variant with ReLU6 runs in io_parallel (hls4ml has no io_stream forward kernel for relu6).
"""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_integration_m4 import _images
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_references import fold_batch_normalization
from trainable_utils import compiler

LEARNING_RATE = 2**-5  # a power of two (see test_trainable_integration_m4.py)
BLOCKS = ['conv_in', 'dw1', 'pw1', 'dw2', 'pw2']


def _model(activation='relu'):
    inp = keras.Input((8, 8, 1), name='x')
    h = inp
    for name, layer in (
        ('conv_in', keras.layers.Conv2D(4, 3, strides=2, padding='same', use_bias=False, name='conv_in')),
        ('dw1', keras.layers.DepthwiseConv2D(3, padding='same', use_bias=False, name='dw1')),
        ('pw1', keras.layers.Conv2D(6, 1, use_bias=False, name='pw1')),
        ('dw2', keras.layers.DepthwiseConv2D(3, strides=2, padding='same', use_bias=False, name='dw2')),
        ('pw2', keras.layers.Conv2D(8, 1, use_bias=False, name='pw2')),
    ):
        h = layer(h)
        h = keras.layers.BatchNormalization(name=f'{name}_bn')(h)
        h = keras.layers.Activation(activation, name=f'{name}_act')(h)
    h = keras.layers.GlobalAveragePooling2D(name='gap')(h)
    return keras.Model(inp, keras.layers.Dense(3, name='out')(h))


def _bench(root, io_type, activation='relu'):
    keras.utils.set_random_seed(13)
    rng = np.random.default_rng(13)
    x, y = _images(rng, 24)
    heldout = _images(rng, 12)
    model = _model(activation)
    reference = fold_batch_normalization(model, seed=5, dtype='float64')
    return Bench(
        root,
        model,
        x,
        y,
        {'name': 'SGD', 'learning_rate': LEARNING_RATE},
        batch_size=4,
        heldout=heldout,
        io_type=io_type,
        reference=reference,
    )


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    root = tmp_path_factory.mktemp('m5')
    return {io_type: _bench(root / io_type, io_type) for io_type in ('io_parallel', 'io_stream')}


def _all_tensors():
    # the convolutions have no bias; the normalization layers have a scale and a bias; the Dense layer has both
    return {
        *(f'{name}/kernel' for name in BLOCKS),
        *(f'{name}_bn/{tensor}' for name in BLOCKS for tensor in ('kernel', 'bias')),
        'out/kernel',
        'out/bias',
    }


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_depthwise_separable_network_trains_like_keras_in_both_io_types(benches, io_type):
    result = benches[io_type].check(f'keras_{io_type}', tier='wide', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['max_ratio'] < TIERS['wide']
    assert set(result['tensors']) == _all_tensors()  # no bias is compared (or trained) for a layer that has none
    assert all(item['update'] > 0 for item in result['tensors'].values())


def test_the_training_step_calls_every_kind_of_backward_kernel(benches):
    for io_type, suffix in (('io_parallel', ''), ('io_stream', '_stream')):
        top = (benches[io_type].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
        for kernel in (
            'dense_backpass',
            'conv2d_backpass',
            'depthwise_conv2d_backpass',
            'batchnorm_backpass',
            'relu_backpass',
        ):
            assert f'nnet::{kernel}{suffix}<' in top, (io_type, kernel)
        assert f'nnet::gap2d_backpass{suffix}<' in top


def test_io_stream_equals_io_parallel_bit_for_bit(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    for name in ('loss.txt', 'heldout.txt', 'order.txt'):
        assert filecmp.cmp(out['io_parallel'] / name, out['io_stream'] / name, shallow=False), name


def test_the_depthwise_separable_network_learns(benches):
    _, out = benches['io_parallel'].run('learns', epochs=15, seed=5)
    lines = benches['io_parallel'].heldout_lines(out)
    assert lines[-1][1] < 0.9 * lines[0][1]  # the held-out loss falls


def test_a_mobilenet_style_variant_with_relu6_trains_like_keras(tmp_path):
    compiler()
    bench = _bench(tmp_path, 'io_parallel', activation='relu6')
    result = bench.check('relu6', tier='wide', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert set(result['tensors']) == _all_tensors()
    top = (bench.project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'nnet::relu6_backpass<' in top
