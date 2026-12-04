"""INT-M2: the io_stream twins of the first kernels (Dense, ReLU, Reshape, softmax) and all optimizers against Keras.

One model with all four kernels, a softmax classifier with cross-entropy, trained with each of the six update rules in
io_parallel and io_stream: each run is compared with Keras (table tier: the forward softmax is a table), and the two io types
must agree bit for bit.
"""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler

OPTIMIZERS = {
    'sgd': {'name': 'SGD', 'learning_rate': 0.0625},
    'sgdm': {'name': 'SGD', 'learning_rate': 0.05, 'momentum': 0.9, 'nesterov': True},
    'adam': {'name': 'Adam', 'learning_rate': 0.01},
    'rmsprop': {'name': 'RMSprop', 'learning_rate': 0.01, 'momentum': 0.5},
    'adadelta': {'name': 'Adadelta', 'learning_rate': 1.0, 'rho': 0.9, 'epsilon': 1e-3},
    'adagrad': {'name': 'Adagrad', 'learning_rate': 0.05},
}


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(6, activation='relu', name='hid')(inp)
    flat = keras.layers.Flatten(name='flat')(keras.layers.Reshape((2, 3), name='shape')(hidden))
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(flat)))


def _softmax_config(config):
    # 65536 table entries: forward probabilities within 3e-3 of Keras. With 16384 (1e-2) Adam, which divides by the
    # root of its second moment, turns that into 5.4% of the update of the hidden bias: just above the 5% table tier.
    config['LayerName']['logits']['Precision']['result'] = 'fixed<28,4,RND,SAT>'
    config['LayerName']['probs']['table_size'] = 65536
    config['LayerName']['probs']['Precision'] = {'exp_table': 'fixed<28,2,RND,SAT>', 'inv_table': 'fixed<28,2,RND,SAT>'}


@pytest.fixture(scope='module', params=sorted(OPTIMIZERS))
def pair(request, tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(4)
    rng = np.random.default_rng(4)
    teacher = rng.uniform(-1, 1, (4, 3))
    x = np.round(rng.uniform(-1, 1, (16, 4)) * 256) / 256
    y = np.eye(3)[np.argmax(x @ teacher, axis=1)]
    model = _model()
    root = tmp_path_factory.mktemp(f'm2_{request.param}')
    benches = {
        io_type: Bench(
            root / io_type,
            model,
            x,
            y,
            OPTIMIZERS[request.param],
            loss='categorical_crossentropy',
            batch_size=4,
            edit=_softmax_config,
            io_type=io_type,
        )
        for io_type in ('io_parallel', 'io_stream')
    }
    return request.param, benches


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_every_rule_trains_like_keras_in_both_io_types(pair, io_type):
    name, benches = pair
    result = benches[io_type].check(f'keras_{io_type}', tier='table', epochs=5, seed=2)
    assert result['passed'], (name, result['tensors'])
    assert result['max_ratio'] < TIERS['table']
    assert {'hid/kernel', 'logits/kernel'} <= set(result['tensors'])  # the gradient crossed ReLU, Reshape and Flatten


def test_io_stream_equals_io_parallel_for_every_rule(pair):
    name, benches = pair
    out = {io_type: bench.run('equal', epochs=5, seed=2)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), (name, path.name)
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False), name
