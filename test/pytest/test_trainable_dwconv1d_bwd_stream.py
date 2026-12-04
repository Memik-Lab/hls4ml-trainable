"""DWCONV1D-BWD-S: a DepthwiseConv1D layer in io_stream: the backward is the adapter twin of the array kernel, so a network
trained in io_stream equals the one trained in io_parallel bit for bit and Keras at the wide tier."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_dwconv1d_bwd import CHANNELS, TOKENS, _model, _train
from trainable_harness import Bench
from trainable_utils import compiler


@pytest.mark.parametrize(
    'kwargs',
    [dict(), dict(padding='same'), dict(kernel=4, strides=2, padding='same'), dict(use_bias=False)],
    ids=['valid', 'same', 'strided_same_even_kernel', 'no_bias'],
)
def test_a_network_with_a_depthwise_convolution_trains_like_keras_in_io_stream(tmp_path, kwargs):
    result = _train(tmp_path, _model(**kwargs), io_type='io_stream')
    assert {'dw/kernel', 'front/kernel', 'out/kernel'} <= set(result['tensors'])


def test_a_network_with_a_depthwise_convolution_trains_in_io_stream_bit_for_bit_like_io_parallel(tmp_path):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model(padding='same')
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, TOKENS * CHANNELS)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (TOKENS * CHANNELS, 2)) * 0.2))
    out = {}
    for io_type in ('io_parallel', 'io_stream'):
        bench = Bench(
            tmp_path / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type=io_type
        )
        out[io_type] = bench.run('equal', epochs=4, seed=3)[1]
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)
