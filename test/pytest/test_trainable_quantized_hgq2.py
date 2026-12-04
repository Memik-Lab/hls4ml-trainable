"""One training step of a small HGQ2 model: the firmware against HGQ2's own step, at fixed bit widths.

Needs HGQ2 (hgq2 0.2.0 asks for keras 3.15 or later; the QKeras tests run with keras 3.14.1): skipped without it. Written
before the mechanism, run first with hgq2 0.2.0 and keras 3.15.1.

HGQ2 learns bit widths while it trains. On the chip they are fixed at synthesis, so the library's step here updates only
the kernels and biases (no bit width, no EBOPs term in the loss): the widths of each element are read once, from the
quantizers of the layer. What is compared is what ``test_trainable_quantized_qkeras`` compares: forward outputs (1e-6),
hidden weights against the library's weights (1e-4 of the largest update), and visible weights against the library's
quantizer applied to the firmware's hidden weights (bit for bit).

HGQ2's rules, measured with hgq2 0.2.0 (the tests are the record):

* the kernel quantizer rounds half up and saturates symmetrically; its gradient is 1 inside the range and 0 outside it
  (a weight beyond the range does not move);
* the bias quantizer and the activation quantizers wrap, and their gradient is 1 everywhere;
* the width of every element is its own (``kif`` arrays); an element of no bits is 0.
"""

import keras
import numpy as np
import pytest
from trainable_quantized_utils import HIDDEN, train_and_dump, weight_name
from trainable_utils import convert

from hls4ml.trainable import config as tcfg

pytest.importorskip('hgq')

from hgq.config import QuantizerConfigScope  # noqa: E402
from hgq.layers import QDense  # noqa: E402
from hgq.utils import trace_minmax  # noqa: E402

LEARNING_RATE = 2**-4
HIDDEN_BITS = 16
TOLERANCE = 1e-4
BATCH = 4
LAYERS = ('hid', 'out')


def _model(fraction_bits, x, scale=0.9, kernel_bits=None, scope=None):
    """Two QDense layers; ``fraction_bits`` 1 and 0 are the narrowest weights (two bits and one bit with the sign).
    ``kernel_bits`` {layer: array} sets the fraction bits of every kernel element; ``scope`` are options of the quantizers
    of the activations."""
    with QuantizerConfigScope(i0=0, f0=fraction_bits):
        with QuantizerConfigScope(place='datalane', **(scope or {})):
            inp = keras.Input((4,), name='x')
            h = QDense(3, name='hid')(inp)
            out = QDense(2, name='out')(h)
    model = keras.Model(inp, out)
    rng = np.random.default_rng(3)
    for name in LAYERS:
        layer = model.get_layer(name)
        for variable in (layer.kernel, layer.bias):
            variable.assign(np.round(rng.uniform(-scale, scale, variable.shape) * 1024) / 1024)
        if kernel_bits and name in kernel_bits:
            layer.kq.quantizer._b.assign(np.asarray(kernel_bits[name], dtype='float32'))
    trace_minmax(model, x)
    return model


def _library_step(model, x, y):
    import tensorflow as tf

    variables = [(name, which, getattr(model.get_layer(name), which)) for name in LAYERS for which in ('kernel', 'bias')]
    with tf.GradientTape() as tape:
        prediction = model(tf.constant(x, 'float32'))
        loss = tf.reduce_sum((prediction - tf.constant(y, 'float32')) ** 2) / len(x)
    gradients = tape.gradient(loss, [variable for _, _, variable in variables])
    result = {}
    for (name, which, variable), gradient in zip(variables, gradients):
        update = LEARNING_RATE * np.array(gradient)
        result[name, which] = (np.array(variable) - update, update)
    return np.array(prediction), result


def _library_visible(model, layer, which, hidden):
    """The library's quantizer applied to ``hidden``: assign it and read the quantized tensor."""
    layer = model.get_layer(layer)
    getattr(layer, which).assign(hidden)
    return np.array(getattr(layer, f'q{which}'))


def _convert(tmp_path, model, **kwargs):
    config = tcfg.config_from_keras_model(
        model, optimizer={'name': 'SGD', 'learning_rate': LEARNING_RATE}, loss='mse', batch_size=BATCH
    )
    config['Model']['HiddenBits'] = HIDDEN_BITS
    return convert(model, config, tmp_path / 'prj', **kwargs)


def _data(target=1.0):
    rng = np.random.default_rng(11)
    x = np.round(rng.uniform(-1, 1, (BATCH, 4)) * 16) / 16
    y = target * np.round(rng.uniform(-1, 1, (BATCH, 2)) * 16) / 16
    return x, y


def _compare_one_step(tmp_path, model, x, y):
    hls_model = _convert(tmp_path, model)
    names = {(layer, which): weight_name(hls_model, layer, which) for layer in LAYERS for which in ('kernel', 'bias')}
    outputs, dumps = train_and_dump(
        tmp_path, hls_model, x, y, [(i, True) for i in range(BATCH)], BATCH, hidden=list(names.values())
    )
    expected_outputs, expected = _library_step(model, x, y)
    np.testing.assert_allclose(outputs, expected_outputs, rtol=0, atol=1e-6, err_msg='forward outputs')
    for (layer, which), (new, update) in expected.items():
        hidden = dumps[names[layer, which] + HIDDEN].reshape(new.shape)
        error = np.abs(hidden - new).max()
        assert error <= TOLERANCE * np.abs(update).max(), f'hidden {layer} {which}: {error}'
        stored = dumps[names[layer, which]].reshape(new.shape)
        np.testing.assert_array_equal(
            stored, _library_visible(model, layer, which, hidden), err_msg=f'visible {layer} {which}'
        )


@pytest.mark.parametrize('fraction_bits', [6, 1, 0])
def test_one_step_of_an_hgq2_model(tmp_path, fraction_bits):
    x, y = _data()
    _compare_one_step(tmp_path, _model(fraction_bits, x), x, y)


def test_one_step_with_a_width_of_its_own_for_every_weight(tmp_path):
    """Per-element widths, an element of no bits among them (its weight is 0 whatever the hidden value)."""
    x, y = _data()
    bits = {'hid': [[6, 4, 0], [3, 7, 2], [5, 5, 1], [6, 2, 4]], 'out': [[5, 0], [6, 3], [2, 6]]}
    _compare_one_step(tmp_path, _model(6, x, kernel_bits=bits), x, y)


def test_a_weight_beyond_the_range_of_its_quantizer_does_not_move(tmp_path):
    """The gradient of the kernel quantizer is 0 outside its range: weights of 1.3 against a range of 0.98 stay where they
    are while the others move; large targets make the biases cross the range of their wrapping quantizer as well."""
    x, y = _data(target=8.0)
    _compare_one_step(tmp_path, _model(6, x, scale=1.3), x, y)


@pytest.mark.parametrize('scale', [0.05, 0.9])
def test_the_converted_widths_are_the_declared_ones_not_those_of_the_initial_values(tmp_path, scale):
    """hls4ml's bit-exact pass shrinks the widths of the quantizer layers and the types of the weights to what the values at
    conversion need (fixed<3,-3> for weights of 0.05); training changes the values. The quantizer layer has the widths its
    HGQ2 quantizer declares, element by element, and the weights keep the type of the configuration."""
    x, _ = _data()
    model = _model(6, x, scale=scale)
    hls_model = _convert(tmp_path, model)
    declared = [np.array(a) for a in model.get_layer('out').iq.quantizer.kif]
    k, b, i = hls_model.graph['out_iq'].attributes['mask_kbi']
    np.testing.assert_array_equal(k.reshape(-1), declared[0].reshape(-1))
    np.testing.assert_array_equal(b.reshape(-1), (declared[0] + declared[1] + declared[2]).reshape(-1))
    np.testing.assert_array_equal(i.reshape(-1), (declared[0] + declared[1]).reshape(-1))
    configured = {
        str(layer.weights['weight'].type.precision) for layer in hls_model.graph.values() if 'weight' in layer.weights
    }
    assert len(configured) == 1 and 'fixed<48,16' in configured.pop()


def test_the_bit_exact_narrowing_cannot_be_asked_for_in_a_trainable_model(tmp_path):
    x, _ = _data()
    with pytest.raises(tcfg.ConfigError, match='BitExact'):
        _convert(tmp_path, _model(6, x), bit_exact=True)


def test_a_saturating_activation_quantizer_is_refused(tmp_path):
    """Its gradient is zero outside the range, which the identity backward of the quantizer layer would not give."""
    x, y = _data()
    hls_model = _convert(tmp_path, _model(6, x, scope={'overflow_mode': 'SAT'}))
    with pytest.raises(NotImplementedError, match='SAT'):
        hls_model.write()


def test_an_hgq2_layer_that_training_has_a_rule_for_is_not_warned_about(tmp_path):
    import warnings

    from hls4ml.trainable.quantized import QuantizedTrainingWarning

    x, _ = _data()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        _convert(tmp_path, _model(6, x))
    assert not [item for item in record if issubclass(item.category, QuantizedTrainingWarning)]


def test_the_hook_on_the_hgq2_handlers_changes_nothing_but_an_attribute(tmp_path, monkeypatch):
    """A model that is not trained, converted with the hook and with upstream's handlers alone: the same graph."""
    from hls4ml.converters.keras_v3._base import registry
    from hls4ml.trainable.hgq2 import HANDLED, AttachTrainingData

    x, _ = _data()
    model = _model(6, x)

    def graph(directory):
        hls_model = convert(model, {'Model': {'Precision': 'fixed<32,10>', 'ReuseFactor': 1}}, tmp_path / directory)
        return [
            (name, layer.class_name, str(layer.get_output_variable().type.precision), 'hgq_training' in layer.attributes)
            for name, layer in hls_model.graph.items()
        ]

    hooked = graph('hooked')
    assert all(isinstance(registry[path], AttachTrainingData) for path in HANDLED)
    for path in HANDLED:
        monkeypatch.setitem(registry, path, registry[path].handler)
    plain = graph('plain')
    assert [row[:3] for row in hooked] == [row[:3] for row in plain]
    assert any(row[3] for row in hooked) and not any(row[3] for row in plain)  # the attribute is all that differs
