"""MHA-BWD-S: the attention backward on streams (the adapter twin) and networks trained in io_stream: equal to io_parallel
bit for bit and to Keras at the table tier."""

import filecmp

import keras
import numpy as np
from test_trainable_mha_bwd import _model, _table, _train
from trainable_harness import Bench
from trainable_utils import compiler


def test_a_network_with_attention_trains_like_keras_in_io_stream(tmp_path):
    result = _train(tmp_path, _model(), io_type='io_stream')
    assert {'mha/query_kernel', 'first/kernel', 'out/kernel'} <= set(result['tensors'])


def test_a_network_with_attention_trains_in_io_stream_bit_for_bit_like_io_parallel(tmp_path):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model()
    mha = model.get_layer('mha')
    rng = np.random.default_rng(7)
    mha.set_weights([rng.uniform(-0.6, 0.6, w.shape) for w in mha.get_weights()])
    x = np.round(rng.uniform(-1, 1, (8, 5 * 6)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (5 * 6, 2)) * 0.2))
    out = {}
    for io_type in ('io_parallel', 'io_stream'):
        bench = Bench(
            tmp_path / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': 2**-4},
            batch_size=4,
            edit=_table,
            io_type=io_type,
        )
        out[io_type] = bench.run('equal', epochs=3, seed=3)[1]
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)
