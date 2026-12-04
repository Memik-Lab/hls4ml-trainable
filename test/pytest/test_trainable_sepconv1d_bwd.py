"""SEPCONV1D-BWD-P: SeparableConv1D trains as the pair of layers hls4ml turns it into (io_parallel), against Keras.

As for SeparableConv2D (test_trainable_sepconv2d_bwd.py): upstream's ``separable_to_depthwise_and_conv`` pass splits
the layer into a DepthwiseConv1D without a bias (``<name>_depthwise``) and a pointwise Conv1D with the bias
(``<name>_pointwise``), which the plugin trains with the kernels of those two layers; the oracle is a Keras model made
of the same two layers. The converter of Keras 3 reads the depthwise kernel of a separable layer through the one-line fix
carried since M5. A layer in front of the separable convolution is trained too (so the gradient has to cross both
layers, and in io_stream the ZeroPadding1D node of a same-padded convolution is on its path).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

TOKENS, CHANNELS = 10, 3


def _model(separable=True, padding='same', strides=1):
    inp = keras.Input((TOKENS, CHANNELS), name='x')
    h = keras.layers.Dense(CHANNELS, name='front')(inp)
    if separable:
        h = keras.layers.SeparableConv1D(4, 3, strides=strides, padding=padding, name='sep')(h)
    else:
        h = keras.layers.DepthwiseConv1D(3, strides=strides, padding=padding, use_bias=False, name='sep_depthwise')(h)
        h = keras.layers.Conv1D(4, 1, name='sep_pointwise')(h)
    h = keras.layers.Activation('relu', name='act')(h)
    h = keras.layers.GlobalAveragePooling1D(name='gap')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _pair(**kwargs):
    """The separable model (what hls4ml converts) and the Keras model of the two layers it becomes (the oracle)."""
    model, reference = _model(True, **kwargs), _model(False, **kwargs)
    depthwise, pointwise, bias = model.get_layer('sep').get_weights()
    reference.get_layer('sep_depthwise').set_weights([depthwise])
    reference.get_layer('sep_pointwise').set_weights([pointwise, bias])
    for name in ('front', 'out'):
        reference.get_layer(name).set_weights(model.get_layer(name).get_weights())
    return model, reference


def _data(seed=3):
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(-1, 1, (8, TOKENS * CHANNELS)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (TOKENS * CHANNELS, 2)) * 0.2))


def test_the_reference_computes_the_function_of_the_separable_layer():
    keras.utils.set_random_seed(0)
    model, reference = _pair()
    x = _data()[0].reshape(-1, TOKENS, CHANNELS)
    np.testing.assert_allclose(reference.predict(x, verbose=0), model.predict(x, verbose=0), atol=1e-5)


def test_the_separable_layer_is_two_layers_of_the_plan(tmp_path):
    model, _ = _pair()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'),
        ('gap', 'gap1d'),
        ('act', 'relu'),
        ('sep_pointwise', 'conv1d'),
        ('sep_depthwise', 'depthwise_conv1d'),
        ('front', 'conv1d'),
    ]


@pytest.mark.parametrize('name,kwargs', [('same', dict()), ('valid', dict(padding='valid')), ('strided', dict(strides=2))])
def test_a_network_with_a_separable_convolution_trains_like_keras(tmp_path, name, kwargs):
    compiler()
    keras.utils.set_random_seed(4)
    model, reference = _pair(**kwargs)
    x, y = _data()
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4, reference=reference)
    result = bench.check(name, tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    # the depthwise layer has no bias to compare: the separable layer has one bias, the pointwise layer's
    assert set(result['tensors']) == {
        'front/kernel', 'front/bias', 'sep_depthwise/kernel', 'sep_pointwise/kernel', 'sep_pointwise/bias', 'out/kernel',
        'out/bias',
    }  # fmt: skip
    assert result['tensors']['sep_depthwise/kernel']['update'] > 1e-3
