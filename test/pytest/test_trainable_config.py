"""INF-CONFIG: the configuration schema (hls4ml's own, with a few keys added) and its errors."""

import keras
import pytest

from hls4ml.trainable import config as tcfg


def _build():
    inp = keras.Input((4,), name='x')
    out = keras.layers.Dense(3, name='dense')(inp)
    return keras.Model(inp, out)


MODEL = _build()


def _model():
    return MODEL


def _hls_config(**kwargs):
    return tcfg.config_from_keras_model(_model(), **kwargs)


def test_trainable_keys_are_added_to_the_stock_config():
    from hls4ml.utils import config_from_keras_model

    stock = config_from_keras_model(_model(), granularity='name')
    cfg = _hls_config(optimizer={'name': 'Adam', 'learning_rate': 0.01}, loss='mse', batch_size=4, epochs=2, seed=7)
    model = cfg['Model']
    assert model['Trainable'] is True
    assert model['Optimizer'] == {'name': 'Adam', 'learning_rate': 0.01, 'beta_1': 0.9, 'beta_2': 0.999, 'epsilon': 1e-07}
    assert model['Losses'] == ['mse']
    assert (model['BatchSize'], model['Epochs'], model['Seed']) == (4, 2, 7)
    # every stock key is still there, with the same value
    for key, value in stock['Model'].items():
        if key != 'Precision':  # a string upstream, a dict here (same mechanism, training variables added)
            assert model[key] == value
    assert cfg['LayerName'].keys() == stock['LayerName'].keys()


def test_not_trainable_is_exactly_upstreams_config():
    from hls4ml.utils import config_from_keras_model

    assert tcfg.config_from_keras_model(_model(), trainable=False) == config_from_keras_model(_model(), granularity='name')


def test_parse_round_trip():
    cfg = _hls_config(optimizer={'name': 'SGD', 'learning_rate': 0.125}, loss='categorical_crossentropy', batch_size=8)
    parsed = tcfg.parse_training_config(cfg)
    assert parsed.trainable is True
    assert (parsed.optimizer.name, parsed.optimizer.params['learning_rate']) == ('SGD', 0.125)
    assert parsed.losses == ['categorical_crossentropy']
    assert parsed.batch_size == 8 and parsed.batch_size_log2 == 3


@pytest.mark.parametrize(
    'edit, message',
    [
        (lambda m: m.update(Optimiser='Adam'), 'Optimiser'),
        (lambda m: m['Optimizer'].update(beta1=0.9), 'beta1'),
        (lambda m: m['Optimizer'].update(name='Nadam'), 'Nadam'),
        (lambda m: m.update(BatchSize=6), 'power of two'),
        (lambda m: m.update(BatchSize=0), 'BatchSize'),
        (lambda m: m.update(Epochs=-1), 'Epochs'),
        (lambda m: m.update(Losses=[]), 'Losses'),
        (lambda m: m.update(Losses=['huber_weird']), 'huber_weird'),
    ],
)
def test_errors_name_the_offending_key(edit, message):
    cfg = _hls_config(optimizer={'name': 'Adam'}, loss='mse', batch_size=4)
    edit(cfg['Model'])
    with pytest.raises(tcfg.ConfigError, match=message):
        tcfg.parse_training_config(cfg)


def test_keys_that_hls4ml_adds_while_converting_are_not_errors():
    cfg = _hls_config(optimizer={'name': 'Adam'}, loss='mse', batch_size=4)
    cfg['Model']['BitExact'] = False
    assert tcfg.parse_training_config(cfg).trainable


def test_the_error_for_a_misspelled_optimizer_key_suggests_the_keras_name():
    cfg = _hls_config(optimizer={'name': 'Adam'}, loss='mse', batch_size=4)
    cfg['Model']['Optimizer']['beta1'] = 0.9
    with pytest.raises(tcfg.ConfigError, match='beta_1'):
        tcfg.parse_training_config(cfg)


@pytest.mark.parametrize(
    'optimizer, row',
    [
        ({'name': 'SGD', 'momentum': 0.9}, 'OPT-SGDM'),
        ({'name': 'RMSprop'}, 'OPT-RMSPROP'),
        ({'name': 'Adadelta'}, 'OPT-ADADELTA'),
        ({'name': 'Adagrad'}, 'OPT-ADAGRAD'),
    ],
)
def test_a_rule_without_firmware_says_which_row_adds_it(optimizer, row, monkeypatch):
    # every rule has its kernel now: take them away to see the message a rule without one gets
    monkeypatch.setattr(tcfg, 'IMPLEMENTED_RULES', {'sgd', 'adam'})
    parsed = tcfg.parse_training_config(_hls_config(optimizer=optimizer, loss='mse', batch_size=4))
    with pytest.raises(NotImplementedError, match=row):
        tcfg.require_implemented(parsed)


def test_compiled_model_supplies_optimizer_and_loss():
    model = _build()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.003, beta_2=0.99), loss='mse')
    cfg = tcfg.config_from_keras_model(model, trainable=True, batch_size=2)
    opt = cfg['Model']['Optimizer']
    assert (opt['name'], opt['learning_rate'], opt['beta_2']) == ('Adam', pytest.approx(0.003), 0.99)
    assert cfg['Model']['Losses'] == ['mse']


def test_compiled_model_with_features_the_firmware_lacks_is_refused():
    model = _build()
    model.compile(optimizer=keras.optimizers.Adam(weight_decay=0.01), loss='mse')
    with pytest.raises(tcfg.ConfigError, match='weight_decay'):
        tcfg.config_from_keras_model(model, trainable=True, batch_size=2)


def test_layer_level_trainable_overrides_the_model_level_flag():
    cfg = _hls_config(optimizer={'name': 'SGD'}, loss='mse', batch_size=2)
    cfg['LayerName']['dense']['Trainable'] = False
    parsed = tcfg.parse_training_config(cfg)
    assert tcfg.layer_trainable(cfg, 'dense', parsed) is False
    assert tcfg.layer_trainable(cfg, 'other', parsed) is True
