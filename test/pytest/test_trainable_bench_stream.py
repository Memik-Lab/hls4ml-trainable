"""TB-S: the test bench of an io_stream project: the same seeding, shuffle, loss and dumps as io_parallel, bit for bit."""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler

LR = 0.0625
BATCH = 4


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(3)
    teacher = rng.uniform(-1, 1, (4, 2))
    quantized = lambda n: np.round(rng.uniform(-1, 1, (n, 4)) * 256) / 256  # noqa: E731
    x, hx = quantized(10), quantized(6)
    y, hy = np.tanh(x @ teacher), np.tanh(hx @ teacher)
    model = _model()
    root = tmp_path_factory.mktemp('tb_s')
    made = {}
    for io_type in ('io_parallel', 'io_stream'):
        made[io_type] = Bench(
            root / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': LR},
            batch_size=BATCH,
            heldout=(hx, hy),
            io_type=io_type,
        )
    return made


def _same_files(first, second):
    names = sorted(path.relative_to(first).as_posix() for path in first.rglob('*') if path.is_file())
    assert names == sorted(path.relative_to(second).as_posix() for path in second.rglob('*') if path.is_file())
    return all(filecmp.cmp(first / name, second / name, shallow=False) for name in names)


def test_every_result_of_a_run_equals_io_parallels_bit_for_bit(benches):
    out_parallel = benches['io_parallel'].run('equal', epochs=4, seed=7)[1]
    out_stream = benches['io_stream'].run('equal', epochs=4, seed=7)[1]
    # order, loss, held-out loss, and the weights of the initial, every epoch and the final dump
    assert _same_files(out_parallel, out_stream)


def test_the_stream_bench_trains_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=5, seed=2)
    assert result['passed'], result['tensors']


def test_the_stream_bench_reads_arguments_dumps_and_resumes_the_same_way(benches):
    stream = benches['io_stream']
    _, whole = stream.run('whole', epochs=4, shuffle=0)
    _, first = stream.run('first', epochs=2, shuffle=0)
    _, second = stream.run('second', epochs=2, shuffle=0, weights=first / 'weights_final')
    assert _same_files(whole / 'weights_final', second / 'weights_final')
    _, frozen = stream.run('frozen', epochs=2, train=0)
    assert _same_files(frozen / 'weights_initial', frozen / 'weights_final')
