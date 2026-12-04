"""Where training a quantized layer does not yet match its library, conversion says so and names the layer.

The models are built from upstream's handlers with the quantizer attributes the converters set, so no quantization library is
needed; the last test goes through a real QKeras conversion where QKeras is installed.
"""

import warnings

import numpy as np
import pytest
from trainable_quantized_utils import ArrayWeights, four_bits
from trainable_utils import convert

import hls4ml
from hls4ml.converters.keras_v2_to_hls import parse_keras_model
from hls4ml.model import ModelGraph
from hls4ml.model.quantizers import BinaryQuantizer, QuantNodeQuantizer
from hls4ml.model.types import FixedPrecisionType
from hls4ml.trainable import config as tcfg
from hls4ml.trainable.quantized import QuantizedTrainingWarning


def no_hidden_copy():
    """A quantizer of weights that training has no rule for yet."""
    return QuantNodeQuantizer(FixedPrecisionType(width=4, integer=1))


def _warnings_of(build):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        build()
    return [str(item.message) for item in record if issubclass(item.category, QuantizedTrainingWarning)]


def _build(tmp_path, quantizer=None, activation_quantizer=None, module=None, training=True, frozen=()):
    """x(2) -> Dense 'hid' -> relu 'act' -> Dense 'out', with what a converter of a quantized model would add."""
    inputs = {'class_name': 'InputLayer', 'config': {'name': 'x', 'batch_input_shape': [None, 2], 'dtype': 'float32'}}
    dense = {'use_bias': True, 'activation': 'linear'}
    layers = [
        inputs,
        {'class_name': 'Dense', 'config': {'name': 'hid', 'units': 2, **dense}},
        {'class_name': 'Activation', 'config': {'name': 'act', 'activation': 'relu'}},
        {'class_name': 'Dense', 'config': {'name': 'out', 'units': 1, **dense}},
    ]
    weights = {('hid', 'kernel'): np.full((2, 2), 0.25), ('hid', 'bias'): np.zeros(2)}
    weights.update({('out', 'kernel'): np.full((2, 1), 0.5), ('out', 'bias'): np.zeros(1)})
    parsed, input_layers, output_layers, _ = parse_keras_model(
        {'class_name': 'Sequential', 'config': {'layers': layers}}, ArrayWeights(weights)
    )
    for layer in parsed:
        if layer['name'] in ('hid', 'out') and quantizer:
            layer['weight_quantizer'], layer['bias_quantizer'] = quantizer(), quantizer()
        if layer['name'] == 'hid' and module:
            layer['module'] = module
        if layer['name'] == 'act' and activation_quantizer:
            layer['activation_quantizer'] = {'class_name': activation_quantizer, 'config': {'bits': 8, 'integer': 0}}
    config = hls4ml.converters.create_config(backend='Vivado', io_type='io_parallel')
    config['OutputDir'] = str(tmp_path / 'prj')
    model_keys = {'Precision': 'fixed<32,12>', 'ReuseFactor': 1}
    if training:
        model_keys.update({'Trainable': True, 'Optimizer': 'SGD', 'Losses': ['mse'], 'BatchSize': 1})
    layer_keys = {name: {'Trainable': False} for name in frozen}
    config['HLSConfig'] = {'Model': model_keys, 'LayerName': layer_keys}
    return ModelGraph.from_layer_list(config, parsed, input_layers, output_layers)


def test_a_quantized_dense_on_tokens_is_named(tmp_path):
    """hls4ml turns it into a convolution without its quantizers: the forward pass is not quantized, trained or not."""
    inputs = {'class_name': 'InputLayer', 'config': {'name': 'x', 'batch_input_shape': [None, 3, 2], 'dtype': 'float32'}}
    dense = {'class_name': 'Dense', 'config': {'name': 'hid', 'units': 2, 'use_bias': True, 'activation': 'linear'}}
    weights = {('hid', 'kernel'): np.full((2, 2), 0.25), ('hid', 'bias'): np.zeros(2)}
    parsed, input_layers, output_layers, _ = parse_keras_model(
        {'class_name': 'Sequential', 'config': {'layers': [inputs, dense]}}, ArrayWeights(weights)
    )
    next(layer for layer in parsed if layer['name'] == 'hid')['weight_quantizer'] = four_bits()
    config = hls4ml.converters.create_config(backend='Vivado', io_type='io_parallel')
    config['OutputDir'] = str(tmp_path / 'prj')
    keys = {'Precision': 'fixed<32,12>', 'ReuseFactor': 1, 'Trainable': True, 'Optimizer': 'SGD', 'Losses': ['mse']}
    config['HLSConfig'] = {'Model': {**keys, 'BatchSize': 1}, 'LayerName': {'hid': {'Trainable': False}}}
    messages = _warnings_of(lambda: ModelGraph.from_layer_list(config, parsed, input_layers, output_layers))
    assert len(messages) == 1 and "layer 'hid'" in messages[0] and 'tokens' in messages[0], messages


def test_quantized_weights_are_named_layer_by_layer(tmp_path):
    messages = _warnings_of(lambda: _build(tmp_path, quantizer=no_hidden_copy))
    assert len(messages) == 2, messages
    for name, message in zip(('hid', 'out'), sorted(messages)):
        assert f"layer '{name}'" in message and 'does not yet match' in message
        assert 'weight_quantizer' in message and 'bias_quantizer' in message


def test_a_quantized_activation_is_named(tmp_path):
    messages = _warnings_of(lambda: _build(tmp_path, activation_quantizer='quantized_tanh'))
    assert len(messages) == 1 and "layer 'act'" in messages[0] and 'quantized_tanh' in messages[0], messages
    assert 'does not yet match' in messages[0]


def test_hgq2_weights_without_a_quantizer_are_named(tmp_path):
    """A layer of the HGQ2 library whose conversion handed over no widths and no full-precision values (here: none were
    attached) is trained as plain weights, and the warning says which layers are not."""
    messages = _warnings_of(lambda: _build(tmp_path, module='hgq.layers.core.dense'))
    assert len(messages) == 1 and "layer 'hid'" in messages[0] and 'HGQ2' in messages[0], messages
    assert 'QDense' in messages[0] and 'hidden copy' in messages[0]


@pytest.mark.parametrize(
    'case',
    [
        {},  # no quantizer at all
        {'quantizer': no_hidden_copy, 'training': False},  # not trained
        {'quantizer': no_hidden_copy, 'frozen': ('hid', 'out')},  # frozen weights are never written
        {'module': 'hgq.layers.core.dense', 'frozen': ('hid',)},
        {'module': 'keras.src.layers.core.dense'},
        {'quantizer': lambda: BinaryQuantizer(bits=2)},  # refused when the project is written, not warned about
        {'quantizer': four_bits},  # QKeras' quantized_bits has its hidden copy
    ],
    ids=['plain', 'not-trained', 'frozen', 'frozen-hgq2', 'keras', 'binary', 'quantized-bits'],
)
def test_no_warning_where_there_is_nothing_to_say(tmp_path, case):
    assert _warnings_of(lambda: _build(tmp_path, **case)) == []


def test_a_frozen_layer_is_left_out_and_the_trained_one_named(tmp_path):
    messages = _warnings_of(lambda: _build(tmp_path, quantizer=no_hidden_copy, frozen=('hid',)))
    assert len(messages) == 1 and "layer 'out'" in messages[0], messages


def _qkeras_activation_model(activation):
    pytest.importorskip('qkeras.qconvolutional')  # not HGQ2's shim of the name
    import keras
    import qkeras.quantizers as quantizers
    from qkeras.qlayers import QActivation, QDense

    makers = {
        'quantized_bits': lambda: quantizers.quantized_bits(8, 0),
        'leaky quantized_relu': lambda: quantizers.quantized_relu(8, 0, negative_slope=0.25),
        'quantized_relu': lambda: quantizers.quantized_relu(8, 0),
    }
    inp = keras.Input((4,), name='x')
    weights = quantizers.quantized_bits(8, 0, alpha=1)
    h = QDense(3, kernel_quantizer=weights, bias_quantizer=weights, name='hid')(inp)
    h = QActivation(makers[activation](), name='act')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


@pytest.mark.parametrize('activation', ['quantized_bits', 'leaky quantized_relu'])
def test_a_converted_qkeras_model_warns_for_its_activation(tmp_path, activation):
    """``quantized_bits`` as an activation is removed by a later pass of the conversion: the warning comes before it."""
    model = _qkeras_activation_model(activation)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    messages = _warnings_of(lambda: convert(model, config, tmp_path / 'prj'))
    assert [message.split("'")[1] for message in messages] == ['act'], messages  # the weights have a hidden copy


def test_a_plain_quantized_relu_has_nothing_to_warn_about(tmp_path):
    """Its backward pass follows the quantizer (zero above the largest output)."""
    model = _qkeras_activation_model('quantized_relu')
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    assert _warnings_of(lambda: convert(model, config, tmp_path / 'prj')) == []
