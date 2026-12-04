"""INF-FLOWS: the trainable pass is in the optimize flow of the Vivado backend; no reuse-factor restriction is needed."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

import hls4ml
from hls4ml.model.flow import get_flow
from hls4ml.trainable import config as tcfg
from hls4ml.utils import config_from_keras_model


def _cnn():
    inp = keras.Input((6, 6, 2), name='x')
    conv = keras.layers.Conv2D(4, (3, 3), activation='relu', name='conv')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(conv)))


def test_the_trainable_pass_is_in_the_optimize_flow_and_runs_before_the_templates():
    backend = hls4ml.backends.get_backend('Vivado')
    flows = [name for name in backend.get_available_flows() if name.startswith('vivado:')]
    assert flows.index('vivado:optimize') < flows.index('vivado:apply_templates') < flows.index('vivado:write')
    assert 'vivado:set_trainable_attributes' in get_flow('vivado:optimize').optimizers


def _reuse(project):
    text = (project / 'firmware' / 'parameters.h').read_text()
    return sorted(
        {line.split('=')[1].strip(' ;') for line in text.splitlines() if 'static const unsigned reuse_factor' in line}
    )


def test_a_trainable_project_keeps_the_reuse_factors_of_its_configuration(tmp_path):
    model = _cnn()
    plain = config_from_keras_model(model, granularity='name')
    plain['Model']['ReuseFactor'] = 2
    convert(model, plain, tmp_path / 'plain').write()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    config['Model']['ReuseFactor'] = 2
    convert(model, config, tmp_path / 'trainable').write()
    assert _reuse(tmp_path / 'plain') == _reuse(tmp_path / 'trainable') == ['2']  # nothing is restricted for training


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 2, 2)) * 0.2))

    def reuse(config):
        config['Model']['ReuseFactor'] = 2

    return Bench(
        tmp_path_factory.mktemp('flows'), _cnn(), x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4, edit=reuse
    )


def test_a_cnn_with_a_reuse_factor_above_one_trains_like_keras(bench):
    # why no restriction is needed: the backward kernels loop over whole tensors and do not depend on how the forward
    # layers are parallelized; earlier kernels had unrolled loops that did
    assert _reuse(bench.project) == ['2']
    result = bench.check('reuse', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
