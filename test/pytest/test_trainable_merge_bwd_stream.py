"""MERGE-OTHER-BWD-S and MAXMIN-BWD-S: the backward kernels of Subtract, Multiply, Average, Maximum, Minimum, Dot and
Concatenate on streams of packets, equal to the array kernels bit for bit; trained models equal in both io types and to
Keras.

hls4ml has no stream kernel for the forward of Dot (only the array one): ours is nnet_utils/nnet_merge_extra.h.
"""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_merge_bwd import (
    CONCAT,
    ELEMENTWISE,
    MODELS,
    QUANTUM,
    _keras_backward,
    _program,
    concat_config,
    data,
)
from trainable_harness import Bench
from trainable_utils import compiler


@pytest.mark.parametrize('op', ['subtract', 'multiply', 'average', 'maximum', 'minimum'])
@pytest.mark.parametrize('packets', [(1, 1, 1), (4, 4, 4), (12, 3, 6)])
def test_an_elementwise_stream_twin_equals_the_array_kernel_bit_for_bit(tmp_path, op, packets):
    rng = np.random.default_rng(1)
    a, b = np.round(rng.uniform(-3, 3, (2, 12)) * 256) / 256
    b[::3] = a[::3]  # ties, for the maximum and the minimum
    g = rng.uniform(-1, 1, 12)
    ga, gb = _program(tmp_path, op, a, b, g, ELEMENTWISE.format(n=12), stream=packets)
    assert (ga[:, 0] == ga[:, 1]).all() and (gb[:, 0] == gb[:, 1]).all()
    want_a, want_b = _keras_backward(op, a, b, g)
    np.testing.assert_allclose(ga[:, 1], want_a, atol=QUANTUM)
    np.testing.assert_allclose(gb[:, 1], want_b, atol=QUANTUM)


@pytest.mark.parametrize('packets', [(1, 1, 1), (1, 3, 3), (1, 9, 9)])
def test_the_dot_stream_twin_equals_the_array_kernel_bit_for_bit(tmp_path, packets):
    rng = np.random.default_rng(2)
    a, b = np.round(rng.uniform(-2, 2, (2, 9)) * 256) / 256
    g = np.array([0.75])
    ga, gb = _program(
        tmp_path, 'dot1d', a, b, g, 'static const unsigned n_in = 9; static const unsigned n_out = 1;', stream=packets
    )
    assert (ga[:, 0] == ga[:, 1]).all() and (gb[:, 0] == gb[:, 1]).all()
    want_a, want_b = _keras_backward('dot1d', a, b, g)
    np.testing.assert_allclose(ga[:, 1], want_a, atol=QUANTUM)
    np.testing.assert_allclose(gb[:, 1], want_b, atol=QUANTUM)


@pytest.mark.parametrize('name', ['vector', 'features', 'tokens', 'cube_middle'])
def test_the_concatenate_stream_twin_equals_the_array_kernel_bit_for_bit(tmp_path, name):
    shape_a, shape_b, axis = CONCAT[name]
    rng = np.random.default_rng(3)
    a, b = rng.uniform(-1, 1, shape_a), rng.uniform(-1, 1, shape_b)
    out_shape = list(shape_a)
    out_shape[(axis - 1 if axis > 0 else axis) % len(shape_a)] += shape_b[(axis - 1 if axis > 0 else axis) % len(shape_a)]
    g = rng.uniform(-1, 1, int(np.prod(out_shape)))
    config = ' '.join(f'static const int {key} = {value};' for key, value in concat_config(shape_a, shape_b, axis).items())
    last = shape_a[-1]
    ga, gb = _program(tmp_path, 'concatenate', a, b, g, config, stream=(out_shape[-1], last, shape_b[-1]))
    assert (ga[:, 0] == ga[:, 1]).all() and (gb[:, 0] == gb[:, 1]).all()
    want_a, want_b = _keras_backward('concatenate', a, b, g.reshape(out_shape), axis)
    np.testing.assert_allclose(ga[:, 1], want_a, atol=QUANTUM)
    np.testing.assert_allclose(gb[:, 1], want_b, atol=QUANTUM)


@pytest.fixture(scope='module', params=list(MODELS))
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


def test_a_model_with_a_merge_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_model_with_a_merge_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['a/kernel']['update'] > 1e-3 and result['tensors']['b/kernel']['update'] > 1e-3
