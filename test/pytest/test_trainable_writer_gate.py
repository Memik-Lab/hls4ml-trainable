"""INF-WRITER-GATE: the trainable writer changes nothing for plain models and adds the training steps for trainable ones."""

import keras
import pytest
from trainable_utils import convert, fake_dense_kind, file_hashes  # noqa: F401

import hls4ml
from hls4ml.trainable import config as tcfg
from hls4ml.trainable import writer as twriter
from hls4ml.utils import config_from_keras_model

# written with a time stamp, so they differ between two writes of the same model
STAMPED = ('hls4ml_config.yml', 'build_lib.sh')


def _build():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Dense(3, name='dense')(inp))


MODEL = _build()


def _write(tmp_path, name, hls_config, writer=None):
    backend = hls4ml.backends.get_backend('Vivado')
    saved = backend.writer
    try:
        if writer is not None:
            backend.writer = writer
        graph = convert(MODEL, hls_config, tmp_path / name)
        graph.write()
    finally:
        backend.writer = saved
    return tmp_path / name


def test_the_vivado_and_vitis_backends_use_their_trainable_writers():
    assert isinstance(hls4ml.backends.get_backend('Vivado').writer, twriter.TrainableVivadoWriter)
    assert isinstance(hls4ml.backends.get_backend('Vitis').writer, twriter.TrainableVitisWriter)


def test_a_plain_project_is_upstreams_project(tmp_path):
    from hls4ml.writer.vivado_writer import VivadoWriter

    config = config_from_keras_model(MODEL, granularity='name')
    ours = _write(tmp_path, 'ours', config)
    stock = _write(tmp_path, 'stock', config, writer=VivadoWriter())
    assert file_hashes(ours, ignore=STAMPED) == file_hashes(stock, ignore=STAMPED)


@pytest.mark.usefixtures('fake_dense_kind')
def test_training_steps_run_only_for_trainable_models(tmp_path):
    calls = []
    twriter.TRAINING_STEPS.append(lambda writer, model, training: calls.append(training.optimizer.name))
    try:
        _write(tmp_path, 'plain', config_from_keras_model(MODEL, granularity='name'))
        assert calls == []
        config = tcfg.config_from_keras_model(MODEL, optimizer='SGD', loss='mse', batch_size=2)
        _write(tmp_path, 'training', config)
        assert calls == ['SGD']
    finally:
        twriter.TRAINING_STEPS.pop()


def test_a_wrong_configuration_fails_before_any_file_is_written(tmp_path):
    config = tcfg.config_from_keras_model(MODEL, optimizer='SGD', loss='mse', batch_size=2)
    config['Model']['Optimiser'] = 'Adam'
    with pytest.raises(tcfg.ConfigError, match='Optimiser'):
        _write(tmp_path, 'bad', config)
    assert not (tmp_path / 'bad' / 'firmware').exists()


def test_a_rule_that_is_not_implemented_yet_fails_before_any_file_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(tcfg, 'IMPLEMENTED_RULES', {'sgd', 'adam'})
    config = tcfg.config_from_keras_model(MODEL, optimizer='Adagrad', loss='mse', batch_size=2)
    with pytest.raises(NotImplementedError, match='OPT-ADAGRAD'):
        _write(tmp_path, 'rms', config)
    assert not (tmp_path / 'rms' / 'firmware').exists()
