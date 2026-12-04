"""SCALE-CSIM: the S and M transformers and a bigger CNN, built with the host compiler and run under the default stack.

The sizes are the ones of the cost model of the plan: S is 32 tokens of width 32 with 2 heads, a feed-forward width of 64
and 2 pre-LN blocks (17 475 parameters); M is 64 tokens of width 64 with 4 heads, a feed-forward width of 128 and 2 blocks
(67 715 parameters); the CNN has two convolutions of 16 and 32 filters on 24 x 24 (about 0.45 M forward multiply-accumulates,
4 899 parameters). Each is trained for one epoch of two batches of four samples against Keras at the table tier, and its
training binary is run on a batch under ``ulimit -s 8192``, the default stack of 8 MiB: the generated training step keeps
the output and the gradient of every layer in local arrays, and the measured stack of the M transformer is 2.6 MiB (S 0.8
MiB, the CNN 0.5 MiB: a floor of the bench), so none of them needs a raised limit. The L transformer (128 tokens of width
128, 4 blocks) needed 19.6 MiB with local arrays: above 4 MiB of arrays the writer declares them static
(test_trainable_static_storage.py). L is not run here: its compile alone takes about 8 minutes.
"""

import subprocess

import keras
import numpy as np
import pytest
from trainable_harness import Bench, save_rows
from trainable_oracle import TIERS
from trainable_utils import compiler

FEATURES = 8
STACK_KIB = 8192  # the default stack of a Linux process


def _transformer(tokens, width, heads, d_ff, blocks):
    inp = keras.Input((tokens, FEATURES), name='x')
    h = keras.layers.Dense(width, name='embed')(inp)
    for b in range(blocks):
        normed = keras.layers.LayerNormalization(name=f'ln1_{b}')(h)
        attended = keras.layers.MultiHeadAttention(num_heads=heads, key_dim=width // heads, name=f'mha_{b}')(normed, normed)
        x1 = keras.layers.Add(name=f'res1_{b}')([h, attended])
        f = keras.layers.Dense(d_ff, activation='relu', name=f'ff1_{b}')(
            keras.layers.LayerNormalization(name=f'ln2_{b}')(x1)
        )
        h = keras.layers.Add(name=f'res2_{b}')([x1, keras.layers.Dense(width, name=f'ff2_{b}')(f)])
    pooled = keras.layers.GlobalAveragePooling1D(name='gap')(h)
    return keras.Model(inp, keras.layers.Dense(3, name='out')(pooled))


def _cnn():
    inp = keras.Input((24, 24, 1), name='x')
    h = keras.layers.Conv2D(16, 3, name='conv1')(inp)
    h = keras.layers.Activation('relu', name='act1')(h)
    h = keras.layers.MaxPooling2D(2, name='pool')(h)
    h = keras.layers.Conv2D(32, 3, name='conv2')(h)
    h = keras.layers.Activation('relu', name='act2')(h)
    h = keras.layers.GlobalAveragePooling2D(name='gap')(h)
    return keras.Model(inp, keras.layers.Dense(3, name='out')(h))


# name -> (model, input shape, parameters)
SIZES = {
    'S': (lambda: _transformer(32, 32, 2, 64, 2), (32, FEATURES), 17475),
    'M': (lambda: _transformer(64, 64, 4, 128, 2), (64, FEATURES), 67715),
    'CNN': (_cnn, (24, 24, 1), 4899),
}
CELLS = [('S', 'io_parallel'), ('S', 'io_stream'), ('M', 'io_parallel'), ('CNN', 'io_parallel'), ('CNN', 'io_stream')]


def _table(config):
    for name, layer in config['LayerName'].items():
        if name.startswith('mha_'):
            layer['ExpTableSize'] = 65536  # the exponential of the attention: the error against Keras scales with the bin
        if name.startswith('ff1_'):
            layer['TableSize'] = 16384


def _bench(tmp_path, size, io_type):
    compiler()
    factory, shape, parameters = SIZES[size]
    keras.utils.set_random_seed(3)
    model = factory()
    assert model.count_params() == parameters
    rng = np.random.default_rng(3)
    x = np.round(rng.uniform(-1, 1, (8, int(np.prod(shape)))) * 256) / 256
    y = np.round(np.tanh(x @ (rng.uniform(-1, 1, (x.shape[1], 3)) * 0.1)) * 256) / 256
    return Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=_table, io_type=io_type)


@pytest.mark.parametrize('size, io_type', CELLS)
def test_the_model_trains_like_keras_and_runs_under_the_default_stack(tmp_path, size, io_type):
    bench = _bench(tmp_path, size, io_type)
    result = bench.check('keras', tier='table', epochs=1, seed=1)
    bad = {tensor: item for tensor, item in result['tensors'].items() if item['ratio'] > TIERS['table']}
    assert result['passed'], bad
    assert all(item['update'] > 0 for item in result['tensors'].values())

    # the training binary on one batch, in a shell whose stack limit is the default (a segmentation fault is -11)
    data = tmp_path / 'one_batch'
    data.mkdir()
    save_rows(data / 'train_x.dat', bench.x[:4])
    save_rows(data / 'train_y.dat', bench.y[:4])
    out = tmp_path / 'under_the_default_stack'
    command = f'ulimit -s {STACK_KIB} && exec nice -n 10 {bench.exe} out={out} data={data} epochs=1 seed=1'
    run = subprocess.run(['bash', '-c', command], cwd=bench.project, capture_output=True, text=True)
    assert run.returncode == 0, (run.returncode, run.stderr[-500:])
    losses = [float(line.split()[3]) for line in run.stdout.splitlines() if line.startswith('epoch')]
    assert len(losses) == 1 and np.isfinite(losses[0])
