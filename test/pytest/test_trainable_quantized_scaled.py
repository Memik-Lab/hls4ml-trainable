"""One training step of a QKeras (v3) model whose kernels have a scale: the firmware against QKeras' own step.

A QKeras layer gives its kernel quantizer ``alpha='auto_po2'`` when the quantizer has none (``quantized_bits(4, 0)``,
``binary()``, ``ternary()``); ``alpha='auto'`` is the same without the power of two. hls4ml turns such a layer into
the layer, which holds the levels (the quantized kernel divided by its scale) and a zero bias, and an ``ApplyAlpha``
layer, which multiplies by the scale of each output channel and adds the bias. QKeras computes the scale from the
current full-precision kernel at every forward pass and takes it as a constant in the backward pass (measured: the
gradient of the kernel is ``x^T dy`` everywhere, beyond the range too). One step therefore changes the weights and
then the scale, and the firmware has to do both (docs/trainable/QUANTIZED-TRAINING.md, section 5).

Written before the mechanism: the tests marked xfail fail until it exists (training refuses an ``ApplyAlpha`` layer:
it has no backward kernel). Skipped where QKeras is not installed. Run first with qkeras-v3 1.2.3, keras 3.14.1.

What is compared, after SGD steps on a batch of four samples (the loss is the sum of the squared errors of a sample,
averaged over the batch, as the firmware defines it): the forward outputs before the update (1e-6); the hidden
weights, in real units, against QKeras' full-precision weights (1e-4 of the largest update); the scale array against
the scale of QKeras' quantizer applied to the firmware's hidden weights (bit for bit for a power of two); and the
levels times the scale against that quantizer's output.
"""

import keras
import numpy as np
import pytest
from test_trainable_quantized_qkeras import BATCH, HIDDEN_BITS, LEARNING_RATE, TOLERANCE, _data, _library_step, _set_weights
from trainable_quantized_utils import HIDDEN, train_and_dump
from trainable_utils import convert

from hls4ml.trainable import config as tcfg

pytest.importorskip(
    'qkeras.qconvolutional'
)  # HGQ2 ships a shim named qkeras (quantizers, qlayers); only QKeras has qconvolutional

from qkeras.qconvolutional import QConv2D  # noqa: E402
from qkeras.qlayers import QDense  # noqa: E402
from qkeras.quantizers import binary, quantized_bits, ternary  # noqa: E402

# the quantizers as a user writes them: no alpha, so the layer makes it 'auto_po2'
KERNELS = {
    'bits4': lambda: quantized_bits(4, 0),
    'bits8': lambda: quantized_bits(8, 0),
    'bits4-auto': lambda: quantized_bits(4, 0, alpha='auto'),
    'binary': binary,
    'ternary': ternary,
}
# hls4ml stores a QKeras binary kernel in one bit, 0 for -1
DECODE = {'binary': lambda stored: 2.0 * stored - 1.0}
EXACT = {'bits4-auto': 1e-6}  # a scale that is not a power of two is held in a fixed type: within its step


def _bias():
    return quantized_bits(8, 0, alpha=1)


def _dense_model(kernel, seed=3):
    inp = keras.Input((4,), name='x')
    h = QDense(3, kernel_quantizer=KERNELS[kernel](), bias_quantizer=_bias(), name='hid')(inp)
    h = keras.layers.ReLU(name='act')(h)
    out = QDense(2, kernel_quantizer=KERNELS[kernel](), bias_quantizer=_bias(), name='out')(h)
    model = keras.Model(inp, out)
    _set_weights(model, seed)
    return model


def _conv_model(kernel):
    inp = keras.Input((4, 4, 1), name='x')
    h = QConv2D(2, 3, kernel_quantizer=KERNELS[kernel](), bias_quantizer=_bias(), name='hid')(inp)
    h = keras.layers.Flatten(name='flat')(h)
    out = QDense(2, kernel_quantizer=KERNELS[kernel](), bias_quantizer=_bias(), name='out')(h)
    model = keras.Model(inp, out)
    _set_weights(model)
    return model


def _quantized(model, layer, hidden):
    """QKeras' quantizer of the kernel of ``layer`` applied to ``hidden``: (quantized kernel, scale per output channel)."""
    import tensorflow as tf

    quantizer = model.get_layer(layer).kernel_quantizer_internal
    quantized = np.array(quantizer(tf.constant(hidden, 'float32')))
    return quantized, np.array(quantizer.scale).reshape(-1)


def _firmware_step(tmp_path, model, x, y, optimizer=None, steps=1, **model_keys):
    config = tcfg.config_from_keras_model(
        model, optimizer=optimizer or {'name': 'SGD', 'learning_rate': LEARNING_RATE}, loss='mse', batch_size=BATCH
    )
    config['Model']['HiddenBits'] = HIDDEN_BITS
    config['Model'].update(model_keys)
    hls_model = convert(model, config, tmp_path / 'prj')
    layers = [layer.name for layer in model.layers if layer.weights]
    arrays = {}
    for name in layers:
        arrays[name, 'kernel'] = hls_model.graph[name].weights['weight'].name
        arrays[name, 'scale'] = hls_model.graph[name + '_alpha'].weights['scale'].name
        arrays[name, 'bias'] = hls_model.graph[name + '_alpha'].weights['bias'].name
    flat = lambda array: array.reshape(len(array), -1)  # noqa: E731
    order = [(i % BATCH, True) for i in range(BATCH * steps)]
    hidden = [arrays[name, which] for name in layers for which in ('kernel', 'bias')]
    outputs, dumps = train_and_dump(tmp_path, hls_model, flat(x), y, order, BATCH, hidden=hidden)
    return outputs, dumps, arrays


def _compare(tmp_path, model, kernel, x, y, optimizer=None):
    outputs, dumps, arrays = _firmware_step(tmp_path, model, x, y, optimizer)
    expected_outputs, expected = _library_step(model, x, y, optimizer)
    np.testing.assert_allclose(outputs[: len(x)], expected_outputs, rtol=0, atol=1e-6, err_msg='forward outputs')
    tolerance = EXACT.get(kernel, 0.0)
    for (layer, which), (new, update) in expected.items():
        hidden = dumps[arrays[layer, which] + HIDDEN].reshape(new.shape)
        error = np.abs(hidden - new).max()
        assert error <= TOLERANCE * np.abs(update).max(), f'hidden {layer} {which}: {error}'
        if which == 'bias':
            stored = dumps[arrays[layer, which]].reshape(new.shape)
            np.testing.assert_array_equal(
                stored, np.array(_bias()(hidden.astype('float32'))), err_msg=f'visible {layer} bias'
            )
            continue
        quantized, scale = _quantized(model, layer, hidden)
        scale_fw = dumps[arrays[layer, 'scale']]
        np.testing.assert_allclose(scale_fw, scale, rtol=0, atol=tolerance, err_msg=f'scale of {layer}')
        levels = DECODE.get(kernel, lambda value: value)(dumps[arrays[layer, 'kernel']].reshape(new.shape))
        np.testing.assert_allclose(levels * scale_fw, quantized, rtol=0, atol=tolerance, err_msg=f'visible {layer} kernel')


@pytest.mark.parametrize('kernel', list(KERNELS))
def test_qkeras_is_straight_through_with_a_scale_and_takes_the_scale_as_a_constant(kernel):
    """What the plan relies on: the gradient of the loss with respect to the full-precision kernel of a layer is ``x^T dy``
    for every element, those beyond the range of the quantizer included (a weight of 3.0 here)."""
    import tensorflow as tf

    rng = np.random.default_rng(5)
    x = np.round(rng.uniform(-1, 1, (4, 4)) * 16) / 16
    target = np.round(rng.uniform(-1, 1, (4, 3)) * 16) / 16
    weights = rng.uniform(-1.5, 1.5, (4, 3)).astype('float32')
    weights[0, 0] = 3.0
    layer = QDense(3, kernel_quantizer=KERNELS[kernel](), bias_quantizer=None, name='d')
    inp = keras.Input((4,))
    model = keras.Model(inp, layer(inp))
    layer.set_weights([weights, np.zeros(3, 'float32')])
    with tf.GradientTape() as tape:
        prediction = model(tf.constant(x, 'float32'))
        loss = tf.reduce_sum((prediction - tf.constant(target, 'float32')) ** 2) / len(x)
    gradient = np.array(tape.gradient(loss, layer.kernel))
    expected = x.T @ (2 * (np.array(prediction) - target) / len(x))
    np.testing.assert_allclose(gradient, expected, rtol=0, atol=1e-6)


def test_the_scaled_quantized_bits_rounds_half_away_from_zero():
    """Not as the unscaled one (ties to even): 0.0625 is half a step of the scale 2^-3 and becomes one step, 0.125."""
    import tensorflow as tf

    quantizer = quantized_bits(4, 0, alpha='auto_po2')
    kernel = tf.constant([[0.875], [0.1875], [-0.1875], [0.0625]], 'float32')
    assert np.array(quantizer(kernel)).reshape(-1).tolist() == [0.875, 0.25, -0.25, 0.125]
    assert np.array(quantizer.scale).reshape(-1).tolist() == [1.0]
    assert np.array(quantized_bits(4, 0, alpha=1)(kernel)).reshape(-1).tolist()[3] == 0.0


@pytest.mark.parametrize('kernel', list(KERNELS))
def test_one_step_of_a_scaled_dense_model(tmp_path, kernel):
    x, y = _data((4,))
    _compare(tmp_path, _dense_model(kernel), kernel, x, y)


@pytest.mark.parametrize('kernel', ['bits4', 'binary', 'ternary'])
def test_one_step_of_a_scaled_convolution(tmp_path, kernel):
    x, y = _data((4, 4, 1))
    _compare(tmp_path, _conv_model(kernel), kernel, x, y)


def _seed_where_the_step_changes_the_scale(kernel):
    """A set of starting weights for which QKeras' own step changes the scale of a channel: otherwise the comparison would
    never see the scale being recomputed."""
    x, y = _data((4,))
    for seed in range(60):
        model = _dense_model(kernel, seed)
        _, expected = _library_step(model, x, y)
        for layer in ('hid', 'out'):
            before = _quantized(model, layer, np.array(model.get_layer(layer).kernel))[1]
            after = _quantized(model, layer, expected[layer, 'kernel'][0])[1]
            if (before != after).any():
                return seed
    raise AssertionError(f'no seed below 60 changes the scale of a {kernel} model in one step')


@pytest.mark.parametrize('kernel', ['bits4', 'binary', 'ternary'])
def test_a_step_that_changes_the_scale_of_a_channel(tmp_path, kernel):
    """The scale is recomputed from the hidden weights after the update: the levels are those of the new scale."""
    seed = _seed_where_the_step_changes_the_scale(kernel)
    x, y = _data((4,))
    _compare(tmp_path, _dense_model(kernel, seed), kernel, x, y)


def test_one_adam_step_of_a_scaled_dense_model(tmp_path):
    """Adam sees the gradient of the full-precision weight (divided by the scale), as QKeras' optimizer does."""
    x, y = _data((4,))
    _compare(
        tmp_path,
        _dense_model('bits4'),
        'bits4',
        x,
        y,
        optimizer={'name': 'Adam', 'learning_rate': 2**-5},
    )


def test_a_scaled_layer_trains_over_several_steps_like_qkeras(tmp_path):
    """Four steps on the same batch (the scale may change along the way): the hidden weights stay with QKeras' (1e-5); the
    scale arrays equal the scale of QKeras' quantizer applied to them."""
    x, y = _data((4,))
    model = _dense_model('bits4', 7)
    steps = 4
    outputs, dumps, arrays = _firmware_step(tmp_path, model, x, y, steps=steps)
    import tensorflow as tf

    optimizer = keras.optimizers.SGD(LEARNING_RATE)
    variables = [model.get_layer(n).kernel for n in ('hid', 'out')] + [model.get_layer(n).bias for n in ('hid', 'out')]
    for _ in range(steps):
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum((model(tf.constant(x, 'float32')) - tf.constant(y, 'float32')) ** 2) / len(x)
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
    for layer in ('hid', 'out'):
        kernel = np.array(model.get_layer(layer).kernel)
        hidden = dumps[arrays[layer, 'kernel'] + HIDDEN].reshape(kernel.shape)
        assert np.abs(hidden - kernel).max() <= 1e-5, f'hidden {layer}: {np.abs(hidden - kernel).max()}'
        np.testing.assert_array_equal(dumps[arrays[layer, 'scale']], _quantized(model, layer, hidden)[1])


REFUSED = {
    'scale_axis': lambda: quantized_bits(4, 0, alpha='auto_po2', scale_axis=0),
    'elements_per_scale': lambda: quantized_bits(4, 0, alpha='auto_po2', elements_per_scale=1),
    'numeric alpha': lambda: quantized_bits(4, 0, alpha=0.5),
    'stochastic': lambda: quantized_bits(4, 0, alpha='auto_po2', use_stochastic_rounding=True),
}


@pytest.mark.parametrize('option', list(REFUSED))
def test_the_scale_options_training_has_no_rule_for_are_refused_by_name(tmp_path, option):
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, QDense(2, kernel_quantizer=REFUSED[option](), bias_quantizer=_bias(), name='out')(inp))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=BATCH)
    with pytest.raises(NotImplementedError, match=option):
        convert(model, config, tmp_path / 'prj').write()


def _conv1d_model(kernel):
    from qkeras.qconvolutional import QConv1D

    inp = keras.Input((5, 2), name='x')
    h = QConv1D(3, 2, kernel_quantizer=KERNELS[kernel](), bias_quantizer=_bias(), name='hid')(inp)
    h = keras.layers.Flatten(name='flat')(h)
    out = QDense(2, kernel_quantizer=KERNELS[kernel](), bias_quantizer=_bias(), name='out')(h)
    model = keras.Model(inp, out)
    _set_weights(model)
    return model


@pytest.mark.parametrize('kernel', ['bits4', 'ternary'])
def test_one_step_of_a_scaled_conv1d_model(tmp_path, kernel):
    x, y = _data((5, 2))
    _compare(tmp_path, _conv1d_model(kernel), kernel, x, y)


def test_one_step_of_a_scaled_dense_model_in_the_resource_strategy(tmp_path):
    """The kernel is stored transposed (outputs first): the channels of the scale are its first axis."""
    x, y = _data((4,))
    model = _dense_model('bits4')
    config = tcfg.config_from_keras_model(
        model, optimizer={'name': 'SGD', 'learning_rate': LEARNING_RATE}, loss='mse', batch_size=BATCH
    )
    config['Model']['Strategy'] = 'Resource'
    config['Model']['HiddenBits'] = HIDDEN_BITS
    hls_model = convert(model, config, tmp_path / 'prj')
    assert hls_model.graph['hid'].get_attr('_weights_transposed')
    names = {
        (layer, which): hls_model.graph[layer if which == 'kernel' else layer + '_alpha'].weights[w].name
        for layer in ('hid', 'out')
        for which, w in (('kernel', 'weight'), ('scale', 'scale'), ('bias', 'bias'))
    }
    hidden = [names['hid', 'kernel'], names['out', 'kernel']]
    flat = lambda array: array.reshape(len(array), -1)  # noqa: E731
    _, dumps = train_and_dump(tmp_path, hls_model, flat(x), y, [(i, True) for i in range(BATCH)], BATCH, hidden=hidden)
    _, expected = _library_step(model, x, y)
    for layer in ('hid', 'out'):
        new = expected[layer, 'kernel'][0]
        stored_hidden = (
            dumps[names[layer, 'kernel'] + HIDDEN].reshape(new.T.shape).T
        )  # the layer's array is (outputs, inputs)
        assert np.abs(stored_hidden - new).max() <= TOLERANCE * np.abs(expected[layer, 'kernel'][1]).max()
        quantized, scale = _quantized(model, layer, stored_hidden)
        np.testing.assert_array_equal(dumps[names[layer, 'scale']], scale)
        levels = dumps[names[layer, 'kernel']].reshape(new.T.shape).T
        np.testing.assert_array_equal(levels * scale, quantized)


def test_a_frozen_layer_with_a_scale_is_converted_and_trains_the_layers_before_it(tmp_path):
    """No rule is needed for a layer that is not trained: even with options training has no rule for, its backward kernel is
    the pass-through of the scale (the gradient has to reach the layer before it)."""
    inp = keras.Input((4,), name='x')
    h = QDense(3, kernel_quantizer=_bias(), bias_quantizer=_bias(), name='first')(inp)
    frozen = quantized_bits(4, 0, alpha='auto_po2', scale_axis=0)
    out = QDense(2, kernel_quantizer=frozen, bias_quantizer=_bias(), name='frozen')(h)
    model = keras.Model(inp, out)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=BATCH)
    config['LayerName']['frozen']['Trainable'] = False
    hls_model = convert(model, config, tmp_path / 'prj')
    hls_model.write()  # raises where the gradient cannot pass the layer


def test_the_scale_stays_in_the_range_of_the_configuration_and_the_clipping_is_counted(tmp_path):
    """Weights of about 0.9 want a scale of 1; the range [-3, -2] holds powers of two of at most 0.25: every channel is
    clipped, at every update, and the counter of the array says so."""
    x, y = _data((4,))
    model = _dense_model('bits4')
    config = tcfg.config_from_keras_model(
        model, optimizer={'name': 'SGD', 'learning_rate': LEARNING_RATE}, loss='mse', batch_size=BATCH
    )
    config['Model']['HiddenBits'] = HIDDEN_BITS
    config['Model']['ScaleExponents'] = [-3, -2]
    hls_model = convert(model, config, tmp_path / 'prj')
    scale = hls_model.graph['hid_alpha'].weights['scale'].name
    kernel = hls_model.graph['hid'].weights['weight'].name
    flat = lambda array: array.reshape(len(array), -1)  # noqa: E731
    _, dumps = train_and_dump(
        tmp_path, hls_model, flat(x), y, [(i, True) for i in range(BATCH)], BATCH, hidden=[kernel], counted=[kernel]
    )
    assert set(dumps[scale]) <= {0.125, 0.25}
    assert dumps[kernel + '_saturations'][0] >= 3  # clipped at the load and at the update


@pytest.mark.parametrize('value', [[8, -8], [1], 'wide', [-30, 4], [1.5, 2]])
def test_scale_exponents_that_are_not_a_range_of_integers_are_refused(tmp_path, value):
    model = _dense_model('bits4')
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=BATCH)
    config['Model']['ScaleExponents'] = value
    with pytest.raises(tcfg.ConfigError, match='ScaleExponents'):
        convert(model, config, tmp_path / 'prj')


def test_a_scaled_layer_is_not_warned_about(tmp_path):
    import warnings

    from hls4ml.trainable.quantized import QuantizedTrainingWarning

    config = tcfg.config_from_keras_model(_dense_model('ternary'), optimizer='SGD', loss='mse', batch_size=BATCH)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        convert(_dense_model('ternary'), config, tmp_path / 'prj')
    assert not [item for item in record if issubclass(item.category, QuantizedTrainingWarning)]
