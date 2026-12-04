"""INT-M3: a CNN (Conv2D, ReLU, MaxPooling2D, Conv2D, global average pooling, softmax with cross-entropy) in both io types.

A small image classifier in the style of the FashionMNIST CNN, trained with Adam: against Keras (table tier: the forward
softmax is a table), bit for bit between io_parallel and io_stream, and the held-out loss falls.
"""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler

SIDE = 10


def _model():
    inp = keras.Input((SIDE, SIDE, 1), name='x')
    h = keras.layers.Conv2D(4, (3, 3), activation='relu', name='conv1')(inp)
    h = keras.layers.MaxPooling2D((2, 2), name='pool')(h)
    h = keras.layers.Conv2D(6, (3, 3), activation='relu', name='conv2')(h)
    h = keras.layers.GlobalAveragePooling2D(name='gap')(h)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(h)))


def _softmax_config(config):
    config['LayerName']['logits']['Precision']['result'] = 'fixed<28,4,RND,SAT>'
    config['LayerName']['probs']['table_size'] = 65536
    config['LayerName']['probs']['Precision'] = {'exp_table': 'fixed<28,2,RND,SAT>', 'inv_table': 'fixed<28,2,RND,SAT>'}


def _images(rng, n):
    """Three classes: a bright blob in the top-left, the top-right or the bottom half, on noise."""
    labels = rng.integers(0, 3, n)
    images = rng.uniform(0, 0.3, (n, SIDE, SIDE))
    for image, label in zip(images, labels):
        if label == 0:
            image[:5, :5] += 0.7
        elif label == 1:
            image[:5, 5:] += 0.7
        else:
            image[5:, :] += 0.7
    flat = np.round(images.reshape(n, -1) * 256) / 256
    return flat, np.eye(3)[labels]


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(7)
    rng = np.random.default_rng(7)
    x, y = _images(rng, 24)
    heldout = _images(rng, 12)
    model = _model()
    root = tmp_path_factory.mktemp('m3')
    return {
        io_type: Bench(
            root / io_type,
            model,
            x,
            y,
            {'name': 'Adam', 'learning_rate': 0.01},
            loss='categorical_crossentropy',
            batch_size=4,
            edit=_softmax_config,
            heldout=heldout,
            io_type=io_type,
        )
        for io_type in ('io_parallel', 'io_stream')
    }


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_cnn_trains_like_keras_in_both_io_types(benches, io_type):
    result = benches[io_type].check(f'keras_{io_type}', tier='table', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['max_ratio'] < TIERS['table']
    assert {'conv1/kernel', 'conv2/kernel', 'logits/kernel'} <= set(
        result['tensors']
    )  # the gradient crossed pool, ReLUs, GAP


def test_io_stream_equals_io_parallel_bit_for_bit(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    for name in ('loss.txt', 'heldout.txt', 'order.txt'):
        assert filecmp.cmp(out['io_parallel'] / name, out['io_stream'] / name, shallow=False), name


def test_the_cnn_learns(benches):
    _, out = benches['io_parallel'].run('learns', epochs=12, seed=5)
    lines = benches['io_parallel'].heldout_lines(out)
    assert lines[-1][1] < 0.9 * lines[0][1]  # the held-out loss falls
    assert lines[-1][2] >= lines[0][2]  # and the accuracy on held-out images does not get worse
