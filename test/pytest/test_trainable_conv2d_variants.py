"""CONV2D-VARIANTS-P: strided, same-padded, 1x1 and non-square Conv2D backward against Keras; dilation refused."""

import keras
import numpy as np
import pytest
from test_trainable_conv2d_bwd import _data, _geometry, _keras_conv_batches, _run
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

VARIANTS = {
    'stride2_valid': dict(height=7, width=7, kernel=(3, 3), strides=(2, 2), padding='valid'),
    'stride2_same': dict(height=6, width=6, kernel=(3, 3), strides=(2, 2), padding='same'),
    'stride2_same_odd': dict(height=7, width=5, kernel=(3, 3), strides=(2, 2), padding='same'),
    'stride_1_2': dict(height=6, width=7, kernel=(2, 3), strides=(1, 2), padding='valid'),
    'same_3x3': dict(height=5, width=5, kernel=(3, 3), strides=(1, 1), padding='same'),
    'same_5x5': dict(height=6, width=6, kernel=(5, 5), strides=(1, 1), padding='same'),
    'same_3x2_rectangular': dict(height=5, width=6, kernel=(3, 2), strides=(1, 1), padding='same'),
    'pointwise_stride2': dict(height=6, width=6, kernel=(1, 1), strides=(2, 2), padding='valid'),
    'pointwise': dict(height=4, width=5, kernel=(1, 1), strides=(1, 1), padding='valid'),
}


@pytest.mark.parametrize('name', sorted(VARIANTS))
def test_every_variant_matches_keras(tmp_path, name):
    variant = VARIANTS[name]
    geometry = _geometry(channels=2, filters=3, **variant)
    weights, bias, batches = _data(hash(name) % 1000, geometry, 2, 2)
    dx, w, b = _run(tmp_path, geometry, weights, bias, batches)
    want_dx, want_w, want_b = _keras_conv_batches(geometry, weights, bias, batches, padding=variant['padding'])
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_a_dilated_convolution_is_refused_before_any_file_is_written(tmp_path):
    # hls4ml cannot convert most dilated convolutions; one it accepts (the attribute is set by hand here) is refused
    inp = keras.Input((8, 8, 1), name='x')
    model = keras.Model(inp, keras.layers.Conv2D(2, 3, name='dilated')(inp))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    next(layer for layer in hls_model.get_layers() if layer.name == 'dilated').set_attr('dilation', 2)
    with pytest.raises(BackwardSupportError, match='dilated.*dilation'):
        plan_backward(hls_model)
    with pytest.raises(BackwardSupportError, match='dilation'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware').exists()


def _resnet_like():
    inp = keras.Input((8, 8, 2), name='x')
    h = keras.layers.Conv2D(4, 3, padding='same', activation='relu', name='c1')(inp)
    h = keras.layers.Conv2D(4, 3, strides=2, padding='same', activation='relu', name='c2')(h)
    h = keras.layers.Conv2D(6, 1, name='c3')(h)  # pointwise
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 8 * 8 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (8 * 8 * 2, 2)) * 0.1))
    return Bench(
        tmp_path_factory.mktemp('variants'), _resnet_like(), x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4
    )


def test_a_network_of_same_strided_and_pointwise_convolutions_trains_like_keras(bench):
    result = bench.check('variants', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'c1/kernel', 'c2/kernel', 'c3/kernel', 'out/kernel'} <= set(result['tensors'])
