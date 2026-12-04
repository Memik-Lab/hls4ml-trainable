"""SOFTMAX-BWD-S: a softmax classifier with cross-entropy in io_stream (no kernel of its own) equals io_parallel."""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler

LR = 0.0625


def _classifier():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(5, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(hidden)))


def _softmax_config(config):
    # as in test_trainable_softmax_bwd.py: the tables of hls4ml's softmax need a narrow input type and a large table
    config['LayerName']['logits']['Precision']['result'] = 'fixed<24,4,RND,SAT>'
    config['LayerName']['probs']['table_size'] = 16384


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(1)
    rng = np.random.default_rng(1)
    teacher = rng.uniform(-1, 1, (4, 3))
    x = np.round(rng.uniform(-1, 1, (16, 4)) * 256) / 256
    y = np.eye(3)[np.argmax(x @ teacher, axis=1)]
    model = _classifier()
    root = tmp_path_factory.mktemp('softmax_stream')
    return {
        io_type: Bench(
            root / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': LR},
            loss='categorical_crossentropy',
            batch_size=4,
            edit=_softmax_config,
            io_type=io_type,
        )
        for io_type in ('io_parallel', 'io_stream')
    }


def test_the_classifier_trains_in_io_stream_like_in_io_parallel(benches):
    out_parallel = benches['io_parallel'].run('softmax', epochs=5, seed=3)[1]
    out_stream = benches['io_stream'].run('softmax', epochs=5, seed=3)[1]
    for name in ('loss.txt', 'order.txt'):
        assert filecmp.cmp(out_parallel / name, out_stream / name, shallow=False), name
    for path in (out_parallel / 'weights_final').iterdir():
        assert filecmp.cmp(path, out_stream / 'weights_final' / path.name, shallow=False), path.name


def test_the_classifier_trains_in_io_stream_like_keras_at_the_table_tier(benches):
    result = benches['io_stream'].check('keras', tier='table', epochs=6, seed=2)
    assert result['passed'], result['tensors']
    assert result['max_ratio'] < TIERS['table']


def test_the_plan_of_the_stream_project_has_no_softmax_step(benches):
    top = (benches['io_stream'].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'softmax_backpass' not in top
    assert 'losses::categorical_crossentropy<loss_config>(prediction, truth, loss, loss_gradient);' in top
