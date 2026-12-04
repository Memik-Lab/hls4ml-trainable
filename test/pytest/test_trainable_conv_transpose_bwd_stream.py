"""CONVT-BWD-S: the transposed convolution backward kernel on streams, equal to the array kernel bit for bit and to Keras."""

import filecmp

import keras
import pytest
from test_trainable_conv_transpose_bwd import MODELS, data
from trainable_harness import Bench
from trainable_utils import compiler

STREAM_MODELS = ['2d_k3_s2_same', '2d_k3_s2_valid', '2d_k5_s3_valid', '2d_s21_same', '2d_no_bias', '1d_k3_s2_same']


@pytest.fixture(scope='module', params=STREAM_MODELS)
def benches(request, tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    build, features = MODELS[request.param]
    x, y = data(features)
    model = build()
    root = tmp_path_factory.mktemp(request.param)
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_transposed_convolution_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_transposed_convolution_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['up/kernel']['update'] > 1e-3
