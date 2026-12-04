"""TB-DUMP: weight dumps and loaders of the test bench: one file per weight array, reloadable, the format of the oracle."""

import subprocess

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import assert_close
from trainable_utils import compiler, run_cpp

LR = 0.0625


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)  # the initial weights are part of the experiment
    rng = np.random.default_rng(1)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    return Bench(tmp_path_factory.mktemp('dumps'), _model(), x, y, {'name': 'SGD', 'learning_rate': LR}, batch_size=4)


def _files(directory):
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def test_every_dump_has_one_file_per_weight_array(bench):
    _, out = bench.run('layout', epochs=2)
    names = sorted(
        f'{kind}{layer.index}.txt' for layer in bench.hls_model.get_layers() if layer.get_weights() for kind in 'wb'
    )
    for directory in ('weights_initial', 'weights_epoch_1', 'weights_epoch_2', 'weights_final'):
        assert sorted(path.name for path in (out / directory).iterdir()) == names
    assert _files(out / 'weights_epoch_2') == _files(out / 'weights_final')


def test_the_oracle_reads_the_dumps(bench):
    _, out = bench.run('oracle', epochs=2, seed=4)
    history = bench.oracle(bench.order(out))
    for epoch in (1, 2):
        assert_close(bench.weights(out / f'weights_epoch_{epoch}'), history[epoch - 1], bench.start, tier='wide')


def test_a_dump_reloads_exactly(bench):
    _, trained = bench.run('trained', epochs=3, seed=2)
    _, reloaded = bench.run('reloaded', epochs=0, weights=trained / 'weights_final')
    assert _files(reloaded / 'weights_initial') == _files(trained / 'weights_final')  # byte for byte
    assert _files(reloaded / 'weights_final') == _files(trained / 'weights_final')


def test_training_can_resume_from_a_dump(bench):
    # without shuffling the order does not depend on the run; SGD has no state to save, so the two halves make the whole
    _, whole = bench.run('whole', epochs=4, shuffle=0)
    _, first = bench.run('first_half', epochs=2, shuffle=0)
    _, second = bench.run('second_half', epochs=2, shuffle=0, weights=first / 'weights_final')
    assert _files(second / 'weights_final') == _files(whole / 'weights_final')


def test_the_firmwares_own_loader_reads_the_dumps(bench, tmp_path):
    _, out = bench.run('format', epochs=1, seed=3)
    firmware = bench.project / 'firmware'
    weights = [weight for layer in bench.hls_model.get_layers() for weight in layer.get_weights()]
    dump = ''.join(
        f'for (int i = 0; i < {w.data_length}; i++) printf("{w.name} %.17g\\n", (double){w.name}[i]);\n' for w in weights
    )
    src = (
        '#include <cstdio>\n#include "training/trainable_weights.h"\nint main() {\nload_initial_weights();\n' + dump + '}\n'
    )
    flags = ['-I', str(firmware), f'-DWEIGHTS_DIR="{out / "weights_final"}"']
    loaded = {}
    for line in run_cpp(tmp_path, src, flags=flags).splitlines():
        name, value = line.split()
        loaded.setdefault(name, []).append(float(value))
    for weight in weights:
        written = [float(v) for v in (out / 'weights_final' / f'{weight.name}.txt').read_text().split(',')]
        assert loaded[weight.name] == written


def test_a_dump_with_the_wrong_number_of_values_is_refused(bench, tmp_path):
    _, out = bench.run('broken', epochs=1)
    broken = tmp_path / 'broken_dump'
    broken.mkdir()
    for path in (out / 'weights_final').iterdir():
        (broken / path.name).write_text(path.read_text())
    victim = next(iter(sorted(broken.iterdir())))
    victim.write_text(victim.read_text().split(',')[0] + '\n')
    result = subprocess.run(
        [str(bench.exe), f'out={tmp_path / "refused"}', 'epochs=0', f'weights={broken}'],
        capture_output=True,
        text=True,
        cwd=bench.project,
    )
    assert result.returncode != 0 and victim.name in result.stderr


def test_a_missing_dump_is_refused(bench, tmp_path):
    result = subprocess.run(
        [str(bench.exe), f'out={tmp_path / "refused"}', 'epochs=0', f'weights={tmp_path / "nowhere"}'],
        capture_output=True,
        text=True,
        cwd=bench.project,
    )
    assert result.returncode != 0 and 'nowhere' in result.stderr
