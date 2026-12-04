"""SOFTMAX-BWD-P: the output softmax of a cross-entropy model needs no backward step; training matches Keras (table tier)."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

LR = 0.0625
N_SAMPLES = 16


def _data(seed, n_classes=3):
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(-1, 1, (N_SAMPLES, 4)) * 256) / 256
    labels = np.argmax(x @ rng.uniform(-1, 1, (4, n_classes)), axis=1)
    return x, np.eye(n_classes)[labels]


def _single_layer():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(inp)))


def _two_layers():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(5, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(hidden)))


def _softmax_config(config):
    # hls4ml's softmax tables are indexed by the top bits of the type of the logits: with the wide default result type of a
    # Dense layer the softmax is constant (refused, see below). A narrow type and a large table make the forward softmax
    # accurate to about 1e-2 in the probabilities (default table: 0.2); the tolerance of this test is the table tier.
    config['LayerName']['logits']['Precision']['result'] = 'fixed<24,4,RND,SAT>'
    config['LayerName']['probs']['table_size'] = 16384


def _bench(tmp_path_factory, model, seed):
    compiler()
    keras.utils.set_random_seed(seed)
    x, y = _data(seed)
    return Bench(
        tmp_path_factory.mktemp('softmax'),
        model(),
        x,
        y,
        {'name': 'SGD', 'learning_rate': LR},
        loss='categorical_crossentropy',
        batch_size=4,
        edit=_softmax_config,
    )


@pytest.fixture(scope='module')
def single(tmp_path_factory):
    return _bench(tmp_path_factory, _single_layer, 0)


@pytest.fixture(scope='module')
def stacked(tmp_path_factory):
    return _bench(tmp_path_factory, _two_layers, 1)


def test_a_softmax_layer_trains_like_keras(single):
    result = single.check('single', tier='table', epochs=6, seed=2)
    assert result['passed'], result['tensors']
    assert result['max_ratio'] < TIERS['table']


def test_a_hidden_layer_trains_through_the_fused_softmax(stacked):
    result = stacked.check('stacked', tier='table', epochs=6, seed=3)
    assert result['passed'], result['tensors']
    assert set(result['tensors']) == {'hid/kernel', 'hid/bias', 'logits/kernel', 'logits/bias'}


def test_the_cross_entropy_falls(single):
    stdout, _ = single.run('falls', epochs=30, seed=4)
    losses = [float(line.split()[3]) for line in stdout.splitlines() if line.startswith('epoch')]
    assert losses[-1] < 0.8 * losses[0]


def test_the_output_softmax_has_no_step_of_its_own(tmp_path):
    model = _single_layer()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='categorical_crossentropy', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [step.layer.name for step in plan] == ['logits']  # the gradient is written for the logits


def test_a_softmax_inside_the_network_has_no_kernel(tmp_path):
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Softmax(name='inner')(keras.layers.Dense(3, name='first')(inp))
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    with pytest.raises(BackwardSupportError, match='inner.*SOFTMAX-BWD-P'):
        plan_backward(convert(model, config, tmp_path / 'prj'))


def test_a_softmax_fed_by_a_wide_type_is_refused_because_it_would_be_constant(tmp_path):
    model = _single_layer()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='categorical_crossentropy', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    with pytest.raises(tcfg.ConfigError, match='softmax.*LayerName.logits.Precision.result'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware').exists()
