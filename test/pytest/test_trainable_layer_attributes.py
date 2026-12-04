"""INF-LAYERATTR: layer nodes of a trainable model carry the Trainable flag and the training types."""

import keras
from trainable_utils import convert

from hls4ml.trainable import config as tcfg
from hls4ml.utils import config_from_keras_model


def _build():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='dense')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


MODEL = _build()


def _graph(tmp_path, edit=None, trainable=True):
    if trainable:
        config = tcfg.config_from_keras_model(MODEL, optimizer='SGD', loss='mse', batch_size=2)
    else:
        config = config_from_keras_model(MODEL, granularity='name')
    if edit:
        edit(config)
    return convert(MODEL, config, tmp_path / 'prj')


def _layers(graph):
    return {layer.name: layer for layer in graph.get_layers()}


def test_every_layer_but_the_input_is_marked(tmp_path):
    layers = _layers(_graph(tmp_path))
    assert [layer.get_attr('trainable') for name, layer in layers.items() if name != 'x'] == [True] * (len(layers) - 1)
    assert layers['x'].get_attr('trainable') is None


def test_layer_flag_overrides_the_model_flag(tmp_path):
    graph = _graph(tmp_path, edit=lambda config: config['LayerName']['dense'].update(Trainable=False))
    layers = _layers(graph)
    assert layers['dense'].get_attr('trainable') is False
    assert layers['out'].get_attr('trainable') is True
    # hls4ml copies LayerName.<l>.Trainable into the attribute itself: a frozen layer still gets its training types
    assert set(layers['dense'].get_attr('training_types')) == set(tcfg.TRAINING_PRECISION_VARS)


def test_training_types_come_from_the_precision_config(tmp_path):
    def narrow(config):
        config['LayerName']['dense']['Precision'] = {'grad': 'fixed<24,8>'}

    layers = _layers(_graph(tmp_path, edit=narrow))
    types = layers['dense'].get_attr('training_types')
    assert set(types) == set(tcfg.TRAINING_PRECISION_VARS)
    assert types['grad'].name == 'dense_grad_t'
    assert (types['grad'].precision.width, types['grad'].precision.integer) == (24, 8)
    wide = layers['out'].get_attr('training_types')['grad']
    assert (wide.precision.width, wide.precision.integer) == (48, 16)


def test_a_plain_model_gets_no_attributes(tmp_path):
    for layer in _graph(tmp_path, trainable=False).get_layers():
        assert layer.get_attr('trainable') is None and layer.get_attr('training_types') is None


def test_trainable_config_has_wide_default_precisions():
    config = tcfg.config_from_keras_model(MODEL, optimizer='SGD', loss='mse', batch_size=2)
    precision = config['Model']['Precision']
    assert isinstance(precision, dict) and precision['default'] == 'fixed<48,16,RND,SAT>'
    assert set(tcfg.TRAINING_PRECISION_VARS) <= set(precision)
    assert precision['opt_v'] == 'fixed<72,16,RND,SAT>'  # the second moment holds g^2: more fractional bits than the rest
    assert {precision[var] for var in ('grad', 'grad_accum', 'opt_m')} == {'fixed<48,16,RND,SAT>'}


def test_a_narrow_default_precision_is_followed_by_every_training_type():
    config = tcfg.config_from_keras_model(MODEL, optimizer='SGD', loss='mse', batch_size=2, default_precision='fixed<18,8>')
    precision = config['Model']['Precision']
    assert {precision[var] for var in tcfg.TRAINING_PRECISION_VARS} == {'fixed<18,8>'}
