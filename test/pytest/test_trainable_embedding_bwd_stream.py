"""EMBED-BWD-S: the Embedding backward kernel on streams, equal to the array kernel bit for bit and to Keras."""

import filecmp

import keras
import pytest
from test_trainable_embedding_bwd import _indices, _model, data
from trainable_harness import Bench
from trainable_utils import compiler


@pytest.fixture(scope='module', params=['flatten', 'gap'])
def benches(request, tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model(request.param)
    x, y = data()
    root = tmp_path_factory.mktemp(request.param)
    return {
        io_type: Bench(
            root / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': 2**-4},
            batch_size=4,
            edit=_indices,
            io_type=io_type,
        )
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_table_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_table_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['emb/kernel']['update'] > 1e-3
