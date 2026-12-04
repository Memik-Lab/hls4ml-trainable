"""INF-VALIDATE: the checks of a trainable model that need the graph, made before any file is written."""

import keras
import pytest
from trainable_utils import convert, fake_dense_kind  # noqa: F401

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import validate

pytestmark = pytest.mark.usefixtures('fake_dense_kind')


def _regression():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hidden')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


def _classifier():
    inp = keras.Input((4,), name='x')
    logits = keras.layers.Dense(3, name='logits')(inp)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(logits))


def _graph(tmp_path, model, loss, edit=None):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss=loss, batch_size=2)
    if edit:
        edit(config)
    return convert(model, config, tmp_path / 'prj')


def _narrow_logits(config):
    # hls4ml's softmax needs a narrow input type (see test_trainable_softmax_bwd.py)
    config['LayerName']['logits']['Precision']['result'] = 'fixed<18,4,RND,SAT>'


def _validate(graph):
    return validate.validate_model(graph, tcfg.parse_training_config(graph.config.config['HLSConfig']))


def test_regression_endpoint_is_the_last_layer(tmp_path):
    endpoint = _validate(_graph(tmp_path, _regression(), 'mse'))
    assert (endpoint.layer.name, endpoint.loss, endpoint.fused_softmax, endpoint.size) == ('out', 'mse', False, 2)


def test_cross_entropy_is_fused_with_the_softmax_output(tmp_path):
    endpoint = _validate(_graph(tmp_path, _classifier(), 'categorical_crossentropy', edit=_narrow_logits))
    assert (endpoint.layer.name, endpoint.fused_softmax, endpoint.size) == ('probs', True, 3)
    assert endpoint.logits_layer.name == 'logits'


def test_cross_entropy_needs_a_softmax_output(tmp_path):
    with pytest.raises(tcfg.ConfigError, match='softmax'):
        _validate(_graph(tmp_path, _regression(), 'categorical_crossentropy'))


def test_mse_on_a_softmax_output_is_refused(tmp_path):
    with pytest.raises(tcfg.ConfigError, match='softmax'):
        _validate(_graph(tmp_path, _classifier(), 'mse'))


def test_one_loss_per_output(tmp_path):
    def two_losses(config):
        config['Model']['Losses'] = ['mse', 'mse']

    with pytest.raises(tcfg.ConfigError, match='one loss per output'):
        _validate(_graph(tmp_path, _regression(), 'mse', edit=two_losses))


def test_models_with_several_inputs_or_outputs_are_refused(tmp_path):
    a, b = keras.Input((4,), name='a'), keras.Input((4,), name='b')
    two_in = keras.Model([a, b], keras.layers.Dense(2, name='out')(keras.layers.Concatenate(name='cat')([a, b])))
    with pytest.raises(tcfg.ConfigError, match='single input'):
        _validate(_graph(tmp_path, two_in, 'mse'))
    x = keras.Input((4,), name='x')
    two_out = keras.Model(x, [keras.layers.Dense(2, name='o1')(x), keras.layers.Dense(2, name='o2')(x)])
    with pytest.raises(tcfg.ConfigError, match='single output'):
        _validate(_graph(tmp_path, two_out, 'mse'))


def test_a_layer_without_training_types_is_an_error(tmp_path):
    graph = _graph(tmp_path, _regression(), 'mse')
    del graph.graph['out'].attributes['training_types']
    with pytest.raises(tcfg.ConfigError, match='training_types'):
        _validate(graph)


def test_the_writer_validates_before_writing_anything(tmp_path):
    graph = _graph(tmp_path, _regression(), 'categorical_crossentropy')
    with pytest.raises(tcfg.ConfigError, match='softmax'):
        graph.write()
    assert not (tmp_path / 'prj' / 'firmware').exists()
