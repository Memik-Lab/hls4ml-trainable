"""SEPCONV2D-BWD-P: SeparableConv2D trains as the pair of layers hls4ml turns it into (io_parallel), against Keras.

Upstream's ``separable_to_depthwise_and_conv`` pass runs in every flow of the Vivado backend and splits the layer into a
DepthwiseConv2D without a bias (``<name>_depthwise``) and a 1x1 Conv2D with the bias (``<name>_pointwise``), which the
plugin trains with the kernels of those two layers; this is the test of that. The oracle is a Keras model made of the same
two layers (it computes the function of the separable layer from the same parameters, with the same gradients).

hls4ml's Keras 3 handler (``converters/keras_v3/conv.py``) could not convert a SeparableConv2D at the pinned commit: it
loaded the weight ``kernel``, which a separable layer does not have. This branch carries the one-line fix (listed in
UPSTREAM_FILES.md); ``test_a_keras_3_separable_convolution_converts_and_computes_like_keras`` covers it.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

SHAPE = (6, 6, 3)


def _model(separable=True, padding='same', strides=1):
    inp = keras.Input(SHAPE, name='x')
    if separable:
        h = keras.layers.SeparableConv2D(4, 3, strides=strides, padding=padding, name='sep')(inp)
    else:
        h = keras.layers.DepthwiseConv2D(3, strides=strides, padding=padding, use_bias=False, name='sep_depthwise')(inp)
        h = keras.layers.Conv2D(4, 1, name='sep_pointwise')(h)
    h = keras.layers.Activation('relu', name='act')(h)
    h = keras.layers.GlobalAveragePooling2D(name='gap')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _pair(**kwargs):
    """The separable model (what hls4ml converts) and the Keras model of the two layers it becomes (the oracle)."""
    model, reference = _model(True, **kwargs), _model(False, **kwargs)
    depthwise, pointwise, bias = model.get_layer('sep').get_weights()
    reference.get_layer('sep_depthwise').set_weights([depthwise])
    reference.get_layer('sep_pointwise').set_weights([pointwise, bias])
    reference.get_layer('out').set_weights(model.get_layer('out').get_weights())
    return model, reference


def _data(seed=3):
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 3)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 3, 2)) * 0.2))


def test_a_keras_3_separable_convolution_converts_and_computes_like_keras(tmp_path):
    # a plain project (no training): the handler of hls4ml's Keras 3 converter loads the depthwise kernel of the layer
    import hls4ml

    keras.utils.set_random_seed(1)
    model, _ = _pair()
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', default_precision='fixed<32,12>')
    hls_model = convert(model, config, tmp_path / 'plain')
    assert [layer.class_name for layer in hls_model.get_layers()][1:3] == ['DepthwiseConv2D', 'PointwiseConv2D']
    hls_model.compile()
    x = _data()[0][:4].reshape(-1, *SHAPE).astype('float32')
    np.testing.assert_allclose(hls_model.predict(x), model.predict(x, verbose=0), atol=2e-3)


def test_the_reference_computes_the_function_of_the_separable_layer():
    keras.utils.set_random_seed(0)
    model, reference = _pair()
    x = _data()[0].reshape(-1, *SHAPE)
    np.testing.assert_allclose(reference.predict(x, verbose=0), model.predict(x, verbose=0), atol=1e-5)


def test_the_separable_layer_is_two_layers_of_the_plan(tmp_path):
    model, _ = _pair()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'),
        ('gap', 'gap2d'),
        ('act', 'relu'),
        ('sep_pointwise', 'conv2d'),
        ('sep_depthwise', 'depthwise_conv2d'),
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
        'sep_depthwise/kernel', 'sep_pointwise/kernel', 'sep_pointwise/bias', 'out/kernel', 'out/bias'
    }  # fmt: skip
    assert result['tensors']['sep_depthwise/kernel']['update'] > 1e-3
