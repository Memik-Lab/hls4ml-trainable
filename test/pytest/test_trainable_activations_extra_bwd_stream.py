"""ACT-EXTRA-BWD-S: the backward kernels of ELU, ThresholdedReLU, softplus, softsign and the hard activations on streams of
packets, equal to the array kernels bit for bit; trained networks equal in both io types and to Keras."""

import filecmp

import numpy as np
import pytest
from test_trainable_activations_extra_bwd import (
    LAYERS,
    THETA,
    TIERS,
    _backward_program,
    _grid,
    _table_config,
    data,
    trained_model,
)
from trainable_harness import Bench
from trainable_utils import compiler

NAMES = ['elu', 'thresholded_relu', 'softplus', 'softsign', 'hard_sigmoid', 'hard_tanh']  # the stateless kernels


@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('packets', [(1, 1), (4, 4), (163, 163)])
def test_the_stream_twin_equals_the_array_kernel_bit_for_bit(tmp_path, name, packets):
    pre = _grid()
    pre = pre[np.abs(pre - THETA) > 2**-8] if name == 'thresholded_relu' else pre
    pre = pre[: (len(pre) // 4) * 4] if packets == (4, 4) else pre
    g = np.random.default_rng(2).uniform(-1, 1, len(pre))
    packet = packets if packets != (163, 163) else (len(pre), len(pre))
    both = _backward_program(tmp_path, name, pre, g, stream=packet)
    assert (both[:, 0] == both[:, 1]).all()


@pytest.fixture(scope='module', params=list(LAYERS))
def benches(request, tmp_path_factory):
    compiler()
    model, reference = trained_model(request.param)
    x, y = data()
    root = tmp_path_factory.mktemp(request.param)
    return request.param, {
        io_type: Bench(
            root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=_table_config,
            io_type=io_type, reference=reference,
        )
        for io_type in ('io_parallel', 'io_stream')
    }  # fmt: skip


def test_a_network_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    _, runs = benches
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in runs.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_network_trains_in_io_stream_like_keras(benches):
    name, runs = benches
    result = runs['io_stream'].check('keras', tier=TIERS.get(name, 'table'), epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
