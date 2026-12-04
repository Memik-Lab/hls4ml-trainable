"""CONV2D-VARIANTS-S: strided, same-padded and 1x1 convolutions in io_stream, equal to io_parallel and to Keras."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_conv2d_bwd import _data, _geometry, _keras_conv_batches
from test_trainable_conv2d_bwd_stream import _both
from test_trainable_conv2d_variants import VARIANTS, _resnet_like
from trainable_harness import Bench
from trainable_utils import compiler


@pytest.mark.parametrize('name', ['stride2_same', 'stride2_valid', 'same_5x5', 'pointwise_stride2', 'stride_1_2'])
def test_the_stream_twin_of_a_variant_equals_the_array_kernel_and_keras(tmp_path, name):
    variant = VARIANTS[name]
    geometry = _geometry(channels=2, filters=3, **variant)
    weights, bias, batches = _data(len(name), geometry, 1, 2)
    pairs = _both(tmp_path, geometry, weights, bias, batches, geometry['n_filt'], geometry['n_chan'])
    assert all(a == b for items in pairs.values() for a, b in items)
    want_dx, want_w, want_b = _keras_conv_batches(geometry, weights, bias, batches, padding=variant['padding'])
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_chan']
    np.testing.assert_allclose(np.array(pairs['g'], dtype=float)[:, 1].reshape(-1, n_in), want_dx, atol=1e-6)
    np.testing.assert_allclose(np.array(pairs['w'], dtype=float)[:, 1].reshape(want_w.shape), want_w, atol=1e-6)


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 8 * 8 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (8 * 8 * 2, 2)) * 0.1))
    model = _resnet_like()
    root = tmp_path_factory.mktemp('variants_stream')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_same_strided_and_pointwise_convolutions_train_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_the_same_padding_of_io_stream_goes_through_a_zero_padding_node(benches):
    # upstream inserts a ZeroPadding2D before the convolution in io_stream (conv_same_pad.py): the plan has its step
    top = (benches['io_stream'].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'zeropad2d_backpass_stream' in top
    parallel = (benches['io_parallel'].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'zeropad2d_backpass' not in parallel  # io_parallel pads inside the convolution


def test_same_strided_and_pointwise_convolutions_train_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'c1/kernel', 'c2/kernel', 'c3/kernel', 'out/kernel'} <= set(result['tensors'])
