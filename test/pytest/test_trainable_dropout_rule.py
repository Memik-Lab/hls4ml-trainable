"""A Dropout of rate 0 is the identity, a Dropout above 0 is an error.

Upstream's converter drops every Dropout layer silently (a no-op for inference), so the training firmware would train a
different model from the Keras one. The rate has to be read from the Keras model before conversion: the check is made by
``config_from_keras_model`` of the trainable plugin, with the layer's name and rate in the message.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.config import ConfigError


def _model(dropout):
    inp = keras.Input((6,), name='x')
    h = keras.layers.Dense(5, activation='relu', name='hid')(inp)
    h = dropout(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _config(model, **kwargs):
    return tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2, **kwargs)


def test_a_dropout_above_zero_is_an_error_naming_the_layer_and_the_rate():
    with pytest.raises(ConfigError) as error:
        _config(_model(keras.layers.Dropout(0.3, name='drop')))
    message = str(error.value)
    assert "'drop'" in message and 'Dropout' in message and '0.3' in message
    assert 'remove' in message and 'rate 0' in message  # what to do about it


@pytest.mark.parametrize(
    'dropout',
    [
        keras.layers.AlphaDropout(0.2),
        keras.layers.GaussianDropout(0.2),
        keras.layers.SpatialDropout1D(0.2),
    ],
    ids=lambda layer: type(layer).__name__,
)
def test_every_kind_of_dropout_is_checked(dropout):
    inp = keras.Input((4, 3), name='x')
    h = dropout(inp)
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten()(h)))
    with pytest.raises(ConfigError, match=type(dropout).__name__):
        _config(model)


def test_a_dropout_inside_a_nested_model_is_found():
    inner_in = keras.Input((5,))
    inner = keras.Model(inner_in, keras.layers.Dropout(0.5, name='inner_drop')(keras.layers.Dense(5)(inner_in)))
    inp = keras.Input((6,), name='x')
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(inner(keras.layers.Dense(5)(inp))))
    with pytest.raises(ConfigError, match='inner_drop'):
        _config(model)


def test_a_dropout_of_rate_zero_is_accepted():
    assert _config(_model(keras.layers.Dropout(0.0)))['Model']['Trainable'] is True


def test_an_inference_configuration_is_upstreams_and_does_not_look_at_dropout():
    config = _config(_model(keras.layers.Dropout(0.3)), trainable=False)
    assert 'Trainable' not in config['Model']


def test_a_model_with_a_dropout_of_rate_zero_trains_like_keras(tmp_path):
    keras.utils.set_random_seed(5)
    model = _model(keras.layers.Dropout(0.0))
    rng = np.random.default_rng(6)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6, 2)) * 0.3))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4)
    assert 'dropout' not in [layer.class_name.lower() for layer in bench.hls_model.get_layers()]
    result = bench.check('dropout0', tier='wide', epochs=3, seed=1)
    assert result['passed'], result['tensors']
