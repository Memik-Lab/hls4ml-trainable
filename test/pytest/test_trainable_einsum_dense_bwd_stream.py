"""EINSUM-BWD-S: EinsumDense in io_stream. hls4ml refuses the layer there (its config asserts io_parallel and it has no
stream kernel); a trainable project takes the layer through the same arithmetic on arrays
(nnet_utils/nnet_einsum_dense_stream.h), and the backward is the adapter twin of the array kernel: a network trained in
io_stream equals the one trained in io_parallel bit for bit and Keras."""

import filecmp

import keras
import pytest
from test_trainable_einsum_dense_bwd import MODELS, data
from trainable_harness import Bench
from trainable_utils import compiler

STREAM_MODELS = ['token_dense', 'no_bias', 'heads', 'kernel_per_token', 'on_the_input']


@pytest.fixture(scope='module', params=STREAM_MODELS)
def benches(request, tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    x, y = data(request.param)
    model = MODELS[request.param]()
    root = tmp_path_factory.mktemp(request.param)
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_model_with_einsum_dense_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_model_with_einsum_dense_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['ein/kernel']['update'] > 1e-3
