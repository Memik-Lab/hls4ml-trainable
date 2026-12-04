"""One training step of a small QKeras (v3) model: the firmware against QKeras' own step.

Written before the mechanism (hidden weight bits, quantized activations in the backward pass): the tests marked xfail fail
until it exists. Skipped where QKeras is not installed. Run first with qkeras-v3 1.2.3, keras 3.14.1.

What is compared, after one SGD step on a batch of four samples (the loss is the sum of the squared errors of a sample,
averaged over the batch, as the firmware defines it):

* the forward outputs before the update, within 1e-6;
* the hidden weights, against QKeras' (full precision) weights after its own step: within 1e-4 of the largest update of
  that tensor (the 'wide' tier of ``trainable_oracle``);
* the visible weights, against QKeras' quantizer applied to the firmware's hidden weights: bit for bit.

The tests that are not marked xfail check what this plan relies on in QKeras itself, and the rule that
``test_trainable_quantized`` stands in for it.
"""

import keras
import numpy as np
import pytest
from test_trainable_quantized import QUANTIZERS as STAND_INS
from trainable_quantized_utils import HIDDEN, four_bits, train_and_dump, weight_name
from trainable_utils import convert

from hls4ml.model.quantizers import QKerasQuantizer
from hls4ml.trainable import config as tcfg
from hls4ml.trainable.quantized import QuantizedTrainingWarning

pytest.importorskip(
    'qkeras.qconvolutional'
)  # HGQ2 ships a shim named qkeras (quantizers, qlayers); only QKeras has qconvolutional

from qkeras.qconvolutional import QConv1D, QConv2D, QDepthwiseConv2D  # noqa: E402
from qkeras.qlayers import QActivation, QDense  # noqa: E402
from qkeras.quantizers import binary, quantized_bits, quantized_po2, quantized_relu, ternary  # noqa: E402

LEARNING_RATE = 2**-4
HIDDEN_BITS = 16
TOLERANCE = 1e-4
BATCH = 4

KERNELS = {
    'bits8': lambda: quantized_bits(8, 0, alpha=1),
    'bits4': lambda: quantized_bits(4, 0, alpha=1),
    'binary': lambda: binary(alpha=1),
    'ternary': lambda: ternary(alpha=1),
}
# the quantizers as objects with alpha=None, which no layer keeps (see test_a_layer_scales_its_default_quantizers)
STANDALONE = {'binary_tanh_gradient': binary, 'ternary_tanh_gradient': ternary}
# hls4ml stores a QKeras binary kernel in one bit, 0 for -1
DECODE = {'binary': lambda stored: 2.0 * stored - 1.0}


def _set_weights(model, seed=3):
    """Weights on a grid of 2^-10 inside (-1, 1): the hidden copies hold them exactly."""
    rng = np.random.default_rng(seed)
    for layer in model.layers:
        if layer.weights:
            layer.set_weights([np.round(rng.uniform(-0.9, 0.9, w.shape) * 1024) / 1024 for w in layer.get_weights()])


def _dense_model(kernel, activation):
    bias = quantized_bits(8, 0, alpha=1)
    inp = keras.Input((4,), name='x')
    h = QDense(3, kernel_quantizer=KERNELS[kernel](), bias_quantizer=bias, name='hid')(inp)
    if activation == 'quantized_relu':
        h = QActivation(quantized_relu(4, 0), name='act')(h)  # saturates at 1 - 2^-4
    else:
        h = keras.layers.ReLU(name='act')(h)
    out = QDense(2, kernel_quantizer=KERNELS[kernel](), bias_quantizer=bias, name='out')(h)
    model = keras.Model(inp, out)
    _set_weights(model)
    return model


def _conv_model(kernel):
    inp = keras.Input((4, 4, 1), name='x')
    h = QConv2D(2, 3, kernel_quantizer=KERNELS[kernel](), bias_quantizer=quantized_bits(8, 0, alpha=1), name='hid')(inp)
    h = keras.layers.Flatten(name='flat')(h)
    out = QDense(2, kernel_quantizer=KERNELS[kernel](), bias_quantizer=quantized_bits(8, 0, alpha=1), name='out')(h)
    model = keras.Model(inp, out)
    _set_weights(model)
    return model


def _other_layer_model(kind):
    """The other layers that have a hidden copy: Conv1D, DepthwiseConv2D, a 1x1 convolution and a Dense on tokens."""
    q, b = quantized_bits(8, 0, alpha=1), quantized_bits(8, 0, alpha=1)
    keyword = {'kernel_quantizer': q, 'bias_quantizer': b, 'name': 'hid'}
    if kind == 'conv1d':
        inp = keras.Input((5, 2), name='x')
        h = QConv1D(3, 2, **keyword)(inp)
    elif kind == 'depthwise':
        inp = keras.Input((4, 4, 2), name='x')
        h = QDepthwiseConv2D(3, depthwise_quantizer=q, bias_quantizer=b, name='hid')(inp)
    elif kind == 'pointwise':
        inp = keras.Input((3, 3, 2), name='x')
        h = QConv2D(3, 1, **keyword)(inp)
    else:
        inp = keras.Input((4, 3), name='x')
        h = QDense(2, **keyword)(inp)
    h = keras.layers.Flatten(name='flat')(h)
    model = keras.Model(inp, QDense(2, kernel_quantizer=q, bias_quantizer=b, name='out')(h))
    _set_weights(model)
    return model


def _library_step(model, x, y, optimizer=None):
    """QKeras' own forward and one step on its full-precision weights (SGD, or the Keras ``optimizer`` given):
    (outputs, {(layer, which): (new, update)})."""
    import tensorflow as tf

    layers = [layer for layer in model.layers if layer.weights]
    variables = [
        (
            layer.name,
            which,
            getattr(layer, 'depthwise_kernel' if which == 'kernel' and not hasattr(layer, 'kernel') else which),
        )
        for layer in layers
        for which in ('kernel', 'bias')
    ]
    with tf.GradientTape() as tape:
        prediction = model(tf.constant(x, 'float32'))
        loss = tf.reduce_sum((prediction - tf.constant(y, 'float32')) ** 2) / len(x)
    gradients = tape.gradient(loss, [variable for _, _, variable in variables])
    result = {}
    if optimizer:
        params = dict(optimizer)
        keras_optimizer = getattr(keras.optimizers, params.pop('name'))(**params)
        before = [np.array(variable) for _, _, variable in variables]
        keras_optimizer.apply_gradients(zip(gradients, [variable for _, _, variable in variables]))
        for (layer, which, variable), old in zip(variables, before):
            result[layer, which] = (np.array(variable), old - np.array(variable))
        for (_, _, variable), old in zip(variables, before):  # leave the model as it was
            variable.assign(old)
        return np.array(prediction), result
    for (layer, which, variable), gradient in zip(variables, gradients):
        update = LEARNING_RATE * np.array(gradient)
        result[layer, which] = (np.array(variable) - update, update)
    return np.array(prediction), result


def _firmware_step(tmp_path, model, x, y, optimizer=None):
    config = tcfg.config_from_keras_model(
        model, optimizer=optimizer or {'name': 'SGD', 'learning_rate': LEARNING_RATE}, loss='mse', batch_size=BATCH
    )
    config['Model']['HiddenBits'] = HIDDEN_BITS
    hls_model = convert(model, config, tmp_path / 'prj')
    names = {
        (layer.name, which): weight_name(hls_model, layer.name, which)
        for layer in model.layers
        if layer.weights
        for which in ('kernel', 'bias')
    }
    flat = lambda array: array.reshape(len(array), -1)  # noqa: E731
    outputs, dumps = train_and_dump(
        tmp_path, hls_model, flat(x), y, [(i, True) for i in range(BATCH)], BATCH, hidden=list(names.values())
    )
    return outputs, dumps, names


def _compare(tmp_path, model, kernel, x, y, optimizer=None):
    # the firmware first: it is converted from the same starting weights
    outputs, dumps, names = _firmware_step(tmp_path, model, x, y, optimizer)
    expected_outputs, expected = _library_step(model, x, y, optimizer)
    np.testing.assert_allclose(outputs, expected_outputs, rtol=0, atol=1e-6, err_msg='forward outputs')
    for (layer, which), (new, update) in expected.items():
        name = names[layer, which]
        hidden = dumps[name + HIDDEN].reshape(new.shape)  # hls4ml keeps Keras' layout of a kernel
        error = np.abs(hidden - new).max()
        assert error <= TOLERANCE * np.abs(update).max(), f'hidden {layer} {which}: {error}'
        quantizer = KERNELS[kernel]() if which == 'kernel' else quantized_bits(8, 0, alpha=1)
        stored = dumps[name].reshape(new.shape)
        if which == 'kernel':
            stored = DECODE.get(kernel, lambda value: value)(stored)
        np.testing.assert_array_equal(
            stored, np.array(quantizer(hidden.astype('float32'))), err_msg=f'visible {layer} {which}'
        )


def _data(shape, seed=11):
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(-1, 1, (BATCH, *shape)) * 16) / 16
    y = np.round(rng.uniform(-1, 1, (BATCH, 2)) * 16) / 16
    return x, y


@pytest.mark.parametrize('kernel', list(KERNELS))
def test_one_step_of_a_quantized_dense_model(tmp_path, kernel):
    x, y = _data((4,))
    _compare(tmp_path, _dense_model(kernel, 'relu'), kernel, x, y)


@pytest.mark.parametrize('kernel', ['bits8', 'binary', 'ternary'])
def test_one_step_of_a_quantized_convolution(tmp_path, kernel):
    x, y = _data((4, 4, 1))
    _compare(tmp_path, _conv_model(kernel), kernel, x, y)


@pytest.mark.parametrize('kernel', ['bits8', 'binary'])
def test_one_step_with_a_quantized_activation(tmp_path, kernel):
    """The gradient through ``quantized_relu`` is QKeras' straight-through rule, zero where QKeras makes it zero."""
    x, y = _data((4,))
    model = _dense_model(kernel, 'quantized_relu')
    inner = keras.Model(model.input, model.get_layer('act').output)
    assert np.array(inner(2.0 * x)).max() == 1.0 - 2.0**-4  # the data do reach the saturation value
    _compare(tmp_path, model, kernel, 2.0 * x, 4.0 * y)


def _library_gradient(name):
    """d quantizer(w) / dw at points inside and outside the range, as the library defines it."""
    import tensorflow as tf

    weights = tf.Variable([-2.0, -0.5, 0.0, 0.125, 0.9, 2.0])
    with tf.GradientTape() as tape:
        quantized = {**KERNELS, **STANDALONE}[name]()(weights)
    return np.array(weights), np.array(tf.convert_to_tensor(tape.gradient(quantized, weights)))


@pytest.mark.parametrize('name', ['bits8', 'bits4', 'binary', 'ternary'])
def test_qkeras_is_straight_through_for_quantized_bits_and_with_alpha_1(name):
    """A factor of 1 for the full-precision weight, also outside the range."""
    _, gradient = _library_gradient(name)
    np.testing.assert_allclose(gradient, np.ones(6), rtol=1e-6)


@pytest.mark.parametrize('name', list(STANDALONE))
def test_qkeras_default_binary_and_ternary_multiply_the_gradient_by_one_minus_tanh_squared(name):
    """Not plain straight-through: the objects ``binary()`` and ``ternary()`` with ``alpha=None``. No layer keeps that
    ``alpha`` (next test), so this is the library's rule for a case that training does not meet."""
    weights, gradient = _library_gradient(name)
    np.testing.assert_allclose(gradient, 1.0 - np.tanh(weights) ** 2, rtol=1e-6)


@pytest.mark.parametrize('quantizer', [binary, ternary, quantized_bits], ids=['binary', 'ternary', 'quantized_bits'])
def test_a_layer_scales_its_default_quantizers(tmp_path, quantizer):
    """QDense gives a kernel quantizer of ``alpha=None`` the scale ``auto_po2``: hls4ml makes the layer and an ``ApplyAlpha``
    layer of it. ``alpha=1`` (the other tests) is the unscaled one. Training the scaled layer is
    ``test_trainable_quantized_scaled.py``; it used to be refused."""
    q = quantizer(8, 0) if quantizer is quantized_bits else quantizer()
    assert QDense(2, kernel_quantizer=q).get_config()['kernel_quantizer']['config']['alpha'] == 'auto_po2'
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, QDense(2, kernel_quantizer=q, bias_quantizer=quantized_bits(8, 0, alpha=1), name='out')(inp))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=BATCH)
    hls_model = convert(model, config, tmp_path / 'prj')
    assert 'ApplyAlpha' in {layer.class_name for layer in hls_model.get_layers()}
    hls_model.write()


@pytest.mark.parametrize('kind', ['conv1d', 'depthwise', 'pointwise'])
def test_one_step_of_the_other_layers_with_a_hidden_copy(tmp_path, kind):
    model = _other_layer_model(kind)
    x, y = _data(model.input_shape[1:])
    _compare(tmp_path, model, 'bits8', x, y)


def test_a_quantized_dense_on_tokens_is_warned_about(tmp_path):
    model = _other_layer_model('token-dense')
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=BATCH)
    with pytest.warns(QuantizedTrainingWarning, match="'hid'.*tokens"):
        convert(model, config, tmp_path / 'prj')


def test_one_adam_step_of_a_quantized_dense_model(tmp_path):
    """The rule works on the hidden copy as the library's optimizer works on its full-precision weights."""
    x, y = _data((4,))
    _compare(tmp_path, _dense_model('bits8', 'relu'), 'bits8', x, y, optimizer={'name': 'Adam', 'learning_rate': 2**-5})


def test_symmetric_quantized_bits_keeps_the_visible_weights_symmetric(tmp_path):
    inp = keras.Input((2,), name='x')
    weights = quantized_bits(4, 0, symmetric=1, alpha=1)
    model = keras.Model(inp, QDense(1, kernel_quantizer=weights, bias_quantizer=weights, name='out')(inp))
    model.get_layer('out').set_weights([np.array([[-0.875], [0.875]]), np.array([0.0])])
    config = tcfg.config_from_keras_model(model, optimizer={'name': 'SGD', 'learning_rate': 2**-1}, loss='mse', batch_size=1)
    hls_model = convert(model, config, tmp_path / 'prj')
    kernel = weight_name(hls_model, 'out', 'kernel')
    x, y = np.array([[1.0, -1.0]]), np.array([[2.0]])  # pushes the first weight up past the top, the second past the bottom
    _, dumps = train_and_dump(tmp_path, hls_model, x, y, [(0, True)], 1, hidden=[kernel])
    assert dumps[kernel + HIDDEN].min() < -0.875 or dumps[kernel + HIDDEN].max() > 0.875
    np.testing.assert_array_equal(dumps[kernel], np.array(weights(dumps[kernel + HIDDEN].astype('float32'))).reshape(-1))
    assert np.abs(dumps[kernel]).max() == 0.875


def test_a_hidden_weight_driven_past_its_range_saturates_where_qkeras_would_not(tmp_path):
    """QKeras' full-precision weight is not bounded; the hidden copy holds two integer bits more than the visible format and
    saturates there. One step towards a far target: QKeras' weight goes past 4, the firmware's stops below it and counts."""
    inp = keras.Input((1,), name='x')
    weights = quantized_bits(8, 0, alpha=1)
    model = keras.Model(inp, QDense(1, kernel_quantizer=weights, bias_quantizer=weights, name='out')(inp))
    model.get_layer('out').set_weights([np.array([[0.5]]), np.array([0.25])])
    x, y = np.ones((1, 1)), np.full((1, 1), 64.0)
    config = tcfg.config_from_keras_model(
        model, optimizer={'name': 'SGD', 'learning_rate': LEARNING_RATE}, loss='mse', batch_size=1
    )
    config['Model']['HiddenBits'] = HIDDEN_BITS
    hls_model = convert(model, config, tmp_path / 'prj')
    kernel = weight_name(hls_model, 'out', 'kernel')
    _, dumps = train_and_dump(tmp_path, hls_model, x, y, [(0, True)], 1, hidden=[kernel], counted=[kernel])
    _, expected = _library_step(model, x, y)
    assert expected['out', 'kernel'][0][0, 0] > 4.0  # the library keeps going
    assert dumps[kernel + HIDDEN][0] == 4.0 - 2.0 ** -(7 + HIDDEN_BITS)  # visible: 7 fraction bits
    assert dumps[kernel + '_saturations'][0] == 1


def test_the_stand_in_for_quantized_bits_is_qkeras_rule():
    """``test_trainable_quantized`` runs without QKeras: its 4-bit rule and type are the library's, ties included."""
    values = np.arange(-40, 41, dtype='float32') / 32
    np.testing.assert_array_equal(STAND_INS['bits4'][1](values), np.array(quantized_bits(4, 0)(values)))
    config = {'class_name': 'quantized_bits', 'config': quantized_bits(4, 0).get_config()}
    config['config'] = {key: config['config'][key] for key in ('bits', 'integer')}
    made = QKerasQuantizer(config)
    assert str(made.hls_type) == str(four_bits().hls_type)
    np.testing.assert_array_equal(made(values), four_bits()(values))


def test_power_of_two_weights_stay_refused(tmp_path):
    """Exponent weights are a later step: the firmware must say so, not train them."""
    inp = keras.Input((4,), name='x')
    out = QDense(2, kernel_quantizer=quantized_po2(4), bias_quantizer=quantized_bits(8, 0, alpha=1), name='out')(inp)
    model = keras.Model(inp, out)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=BATCH)
    with pytest.raises(NotImplementedError):
        convert(model, config, tmp_path / 'prj').write()
