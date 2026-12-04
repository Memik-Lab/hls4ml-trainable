"""INF-STRICT-BACKWARD: layers that the training firmware cannot train are refused with a message, not trained wrong.

A clipped ReLU (``ReLU(max_value=...)``, hls4ml's ``ClippedReLU``) compiles since upstream added its forward kernel, but the
training firmware has no backward kernel for it.

Binary and ternary layers (``BinaryDense`` and ``TernaryDense``, QKeras ``binary`` and ``ternary``) are trained through a
hidden copy of their weights (test_trainable_quantized.py); a binary or ternary quantizer that training has no rule for is
refused, since the kernels would update the stored values and ignore the quantizer.
"""

from types import SimpleNamespace

import keras
import numpy as np
import pytest
from trainable_utils import convert

import hls4ml
from hls4ml.converters.keras_v2_to_hls import parse_keras_model
from hls4ml.model import ModelGraph
from hls4ml.model.quantizers import BinaryQuantizer, QKerasBinaryQuantizer, TernaryQuantizer
from hls4ml.model.types import FixedPrecisionType, XnorPrecisionType
from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError
from hls4ml.trainable.quantized import binary_or_ternary


def _clipped(max_value):
    inp = keras.Input((4,), name='x')
    h = keras.layers.Dense(3, name='hid')(inp)
    h = keras.layers.ReLU(max_value=max_value, name='clip')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('max_value', [6.0, 1.0, 2.5])
def test_a_clipped_relu_on_the_gradient_path_is_refused(tmp_path, max_value, io_type):
    model = _clipped(max_value)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj', io_type=io_type)
    assert hls_model.graph['clip'].get_attr('activation') == 'clippedrelu'  # the layer this test is about
    with pytest.raises(BackwardSupportError, match='clip'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()


def test_a_clipped_relu_model_that_is_not_trained_is_written(tmp_path):
    model = _clipped(6.0)
    hls_model = convert(model, {'Model': {'Precision': 'fixed<16,6>', 'ReuseFactor': 1}}, tmp_path / 'prj')
    hls_model.write()
    assert (tmp_path / 'prj' / 'firmware' / 'myproject.cpp').exists()


class _Weights:
    """The weight reader of upstream's Keras 2 converter, from arrays in memory."""

    def __init__(self, weights):
        self.weights = weights

    def get_weights_data(self, layer_name, var_name):
        return self.weights.get((layer_name, var_name))


def _keras2_model(tmp_path, hidden_class, training=True, model_keys=None, layer_keys=None):
    """A two-layer model whose first layer is ``hidden_class``, built by upstream's own Keras 2 handlers.

    ``BinaryDense`` and ``TernaryDense`` have no Keras 3 class: this is the route by which hls4ml makes them.
    """

    def dense(cls, name, units):
        config = {'name': name, 'units': units, 'use_bias': True, 'activation': 'linear', 'dtype': 'float32'}
        return {'class_name': cls, 'config': config}

    inputs = {'name': 'x', 'batch_input_shape': [None, 4], 'dtype': 'float32'}
    layers = [{'class_name': 'InputLayer', 'config': inputs}, dense(hidden_class, 'hid', 3), dense('Dense', 'out', 2)]
    rng = np.random.default_rng(1)
    shapes = {('hid', 'kernel'): (4, 3), ('hid', 'bias'): (3,), ('out', 'kernel'): (3, 2), ('out', 'bias'): (2,)}
    reader = _Weights({key: rng.uniform(-1, 1, shape) for key, shape in shapes.items()})
    parsed, input_layers, output_layers, _ = parse_keras_model(
        {'class_name': 'Sequential', 'config': {'layers': layers}}, reader
    )
    model_config = {'Precision': 'fixed<18,8>', 'ReuseFactor': 1, **(model_keys or {})}
    if training:
        model_config.update({'Trainable': True, 'Optimizer': 'SGD', 'Losses': ['mse'], 'BatchSize': 2})
    config = hls4ml.converters.create_config(backend='Vivado', io_type='io_parallel')
    config['OutputDir'] = str(tmp_path / 'prj')
    config['HLSConfig'] = {'Model': model_config, 'LayerName': layer_keys or {}}
    return ModelGraph.from_layer_list(config, parsed, input_layers, output_layers)


def _stochastic_binary():
    """The object upstream makes for QKeras' ``stochastic_binary``-like settings that training has no rule for."""
    config = {'class_name': 'binary', 'config': {'alpha': None, 'use_01': False, 'use_stochastic_rounding': True}}
    quantizer = QKerasBinaryQuantizer.__new__(QKerasBinaryQuantizer)
    quantizer.qkeras_config, quantizer.bits, quantizer.alpha = config, 1, None
    quantizer.hls_type = XnorPrecisionType()
    quantizer.binary_quantizer = BinaryQuantizer(1)
    quantizer.quantizer_fn = lambda data: SimpleNamespace(numpy=lambda: np.where(data >= 0, 1.0, -1.0))
    return quantizer


@pytest.mark.parametrize('hidden', ['BinaryDense', 'TernaryDense'])
def test_a_binary_or_ternary_layer_is_trained_through_a_hidden_copy(tmp_path, hidden):
    hls_model = _keras2_model(tmp_path, hidden)
    assert hls_model.graph['hid'].get_attr('weight_quantizer') is not None  # the layer this test is about
    hls_model.write()
    declared = (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_weights.h').read_text()
    assert f'{hls_model.graph["hid"].weights["weight"].name}_hidden' in declared


def test_a_binary_quantizer_that_training_has_no_rule_for_is_refused(tmp_path):
    hls_model = _keras2_model(tmp_path, 'Dense')
    layer = hls_model.graph['hid']
    layer.weights['weight'].quantizer = layer.attributes['weight_quantizer'] = _stochastic_binary()
    with pytest.raises(NotImplementedError, match=r"'hid'.*no rule"):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()


@pytest.mark.parametrize('hidden', ['BinaryDense', 'TernaryDense'])
def test_a_frozen_binary_or_ternary_layer_is_written_without_a_hidden_copy(tmp_path, hidden):
    """Nothing is written to its weights; the backward pass reads them as they are (test_trainable_quantized.py)."""
    hls_model = _keras2_model(tmp_path, hidden, layer_keys={'hid': {'Trainable': False}})
    hls_model.write()
    declared = (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_weights.h').read_text()
    assert f'{hls_model.graph["hid"].weights["weight"].name}_hidden' not in declared


def test_a_frozen_binary_quantizer_that_training_has_no_rule_for_is_written(tmp_path):
    hls_model = _keras2_model(tmp_path, 'Dense', layer_keys={'hid': {'Trainable': False}})
    layer = hls_model.graph['hid']
    layer.weights['weight'].quantizer = layer.attributes['weight_quantizer'] = _stochastic_binary()
    hls_model.write()
    assert (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_top.h').exists()


def test_a_plain_dense_built_the_same_way_is_written(tmp_path):
    _keras2_model(tmp_path, 'Dense').write()
    assert (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_top.h').exists()


@pytest.mark.parametrize('hidden', ['BinaryDense', 'TernaryDense'])
def test_a_binary_or_ternary_model_that_is_not_trained_is_written(tmp_path, hidden):
    _keras2_model(tmp_path, hidden, training=False).write()
    assert (tmp_path / 'prj' / 'firmware' / 'myproject.cpp').exists()


@pytest.mark.parametrize(
    'quantizer, refused',
    [
        (BinaryQuantizer(bits=1), True),
        (BinaryQuantizer(bits=2), True),
        (TernaryQuantizer(), True),
        (SimpleNamespace(hls_type=FixedPrecisionType(width=8, integer=2)), False),  # a quantizer of 8 bits
        (None, False),
    ],
)
def test_which_quantizers_count_as_binary_or_ternary(quantizer, refused):
    assert binary_or_ternary(quantizer) is refused
