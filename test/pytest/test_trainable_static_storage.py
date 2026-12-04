"""SCALE-CSIM: static storage for the arrays of a training step that would not fit the stack.

The generated ``train_step`` keeps the output and the gradient of every layer in local arrays. Their bytes grow with the
model (the L transformer: about 19 MiB, more than the default stack of 8 MiB), so above a threshold the writer declares
them ``static``. ``Model.StaticStorage`` is ``'auto'`` (the default: by the size), ``True`` or ``False``. A model below the
threshold gets exactly the code it had before.
"""

import re
import subprocess

import keras
import numpy as np
import pytest
from test_trainable_scale_csim import SIZES
from test_trainable_scale_csim import _table as table
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import top

OPTIMIZER = {'name': 'SGD', 'learning_rate': 2**-6}
STACK_KIB = 8192  # the default stack of a Linux process


def _tokens(count):
    """A Dense applied to every token: little code to compile, and arrays of count x 16 values."""
    inp = keras.Input((count, 4), name='x')
    h = keras.layers.Dense(16, activation='relu', name='a')(inp)
    h = keras.layers.Dense(16, activation='relu', name='b')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _written(tmp_path, count, io_type='io_parallel', static=None, name='prj'):
    keras.utils.set_random_seed(5)
    model = _tokens(count)
    config = tcfg.config_from_keras_model(model, optimizer=OPTIMIZER, loss='mse', batch_size=4)
    if static is not None:
        config['Model']['StaticStorage'] = static
    convert(model, config, tmp_path / name, io_type=io_type).write()
    return tmp_path / name / 'firmware'


def _step(firmware):
    text = (firmware / 'training' / 'trainable_top.h').read_text()
    return text[text.index('inline void train_step') :]


def _declarations(step):
    """The local array declarations of the step (not the arguments, not the references that alias another array)."""
    return re.findall(r'^    (?:static )?([\w:<>]+) (\w+)\[([0-9*]+)\];', step, re.M)


def _bytes_of_the_arrays(firmware):
    """The bytes of the local arrays of an io_parallel step, counted from the generated text alone."""
    widths = {}
    for header in ('defines.h', 'training/trainable_defines.h', 'training/trainable_parameters.h'):
        text = (firmware / header).read_text()
        for width, name in re.findall(r'typedef\s+ap_u?(?:fixed|int)\s*<\s*(\d+)[^;]*?>\s+(\w+)\s*;', text):
            widths[name] = int(width)
    total = 0
    for type_name, _, size in _declarations(_step(firmware)):
        count = int(np.prod([int(factor) for factor in size.split('*')]))
        total += count * 8 * ((widths[type_name] + 63) // 64)  # an ap_fixed of up to 64 bits lives in one 64-bit word
    return total


@pytest.mark.parametrize('value', ['auto', True, False])
def test_the_key_is_read(value):
    hls_config = {
        'Model': {'Trainable': True, 'Optimizer': 'SGD', 'Losses': ['mse'], 'BatchSize': 2, 'StaticStorage': value}
    }
    assert tcfg.parse_training_config(hls_config).static_storage == value


def test_the_default_is_auto_and_other_values_are_refused():
    hls_config = {'Model': {'Trainable': True, 'Optimizer': 'SGD', 'Losses': ['mse'], 'BatchSize': 2}}
    assert tcfg.parse_training_config(hls_config).static_storage == 'auto'
    for bad in ('yes', 1, 0, None):
        hls_config['Model']['StaticStorage'] = bad
        with pytest.raises(tcfg.ConfigError, match='StaticStorage'):
            tcfg.parse_training_config(hls_config)
    del hls_config['Model']['StaticStorage']
    hls_config['Model']['StaticStorge'] = True
    with pytest.raises(tcfg.ConfigError, match='StaticStorage'):
        tcfg.parse_training_config(hls_config)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_small_model_gets_no_static_array(tmp_path, io_type):
    step = _step(_written(tmp_path, 8, io_type))
    assert _declarations(step)
    assert not re.search(r'^\s*static ', step, re.M)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_forcing_it_changes_nothing_but_the_storage_of_the_local_arrays(tmp_path, io_type):
    plain = _step(_written(tmp_path, 8, io_type, name='plain'))
    forced = _step(_written(tmp_path, 8, io_type, static=True, name='forced'))
    kept = _step(_written(tmp_path, 8, io_type, static=False, name='kept'))
    assert kept == plain
    changed = [line for line in forced.splitlines() if line.startswith('    static ')]
    assert len(changed) == len(_declarations(plain)) and changed
    assert all(re.fullmatch(r'    static [\w:<>]+ \w+\[[0-9*]+\];', line) for line in changed), changed
    unforced = [line.replace('    static ', '    ', 1) if line in changed else line for line in forced.splitlines()]
    assert [line for line in unforced if not line.startswith('    //')] == plain.splitlines()


def test_auto_compares_the_bytes_of_the_arrays_with_the_threshold(tmp_path, monkeypatch):
    size = _bytes_of_the_arrays(_written(tmp_path, 64, name='measured'))
    assert size > 64 * 16 * 8  # at least one array of 64 tokens of 16 values
    monkeypatch.setattr(top, 'STATIC_STORAGE_BYTES', size)
    assert '    static ' not in _step(_written(tmp_path, 64, name='at_the_threshold'))
    monkeypatch.setattr(top, 'STATIC_STORAGE_BYTES', size - 1)
    assert '    static ' in _step(_written(tmp_path, 64, name='above_the_threshold'))


def test_the_threshold_is_half_of_the_default_stack():
    assert top.STATIC_STORAGE_BYTES == STACK_KIB * 1024 // 2


def _run_under(bench, tmp_path, name, stack_kib):
    out = tmp_path / name
    command = f'ulimit -s {stack_kib} && exec nice -n 10 {bench.exe} out={out} epochs=1 seed=1'
    return subprocess.run(['bash', '-c', command], cwd=bench.project, capture_output=True, text=True), out


def _same_weights(bench_a, out_a, bench_b, out_b):
    a, b = bench_a.weights(out_a / 'weights_final'), bench_b.weights(out_b / 'weights_final')
    for layer in a:
        for tensor in a[layer]:
            np.testing.assert_array_equal(a[layer][tensor], b[layer][tensor])


def _transformer_bench(tmp_path, static):
    """The M transformer of SCALE-CSIM (about 2.4 MiB of arrays; its binary needs about 2.6 MiB of stack)."""
    compiler()
    factory, shape, parameters = SIZES['M']
    keras.utils.set_random_seed(3)
    model = factory()
    assert model.count_params() == parameters
    rng = np.random.default_rng(3)
    x = np.round(rng.uniform(-1, 1, (8, int(np.prod(shape)))) * 256) / 256
    y = np.round(np.tanh(x @ (rng.uniform(-1, 1, (x.shape[1], 3)) * 0.1)) * 256) / 256

    def edit(config):
        table(config)
        if static is not None:
            config['Model']['StaticStorage'] = static

    return Bench(tmp_path, model, x, y, OPTIMIZER, batch_size=4, edit=edit)


def test_a_model_that_needs_it_builds_and_trains_on_a_small_stack(tmp_path, monkeypatch):
    # the threshold is lowered so that 'auto' takes this model (compiling one above 4 MiB takes many minutes), and the stack
    # of the run is 1 MiB, which the local arrays do not fit
    monkeypatch.setattr(top, 'STATIC_STORAGE_BYTES', 1024 * 1024)
    auto = _transformer_bench(tmp_path / 'auto', None)
    local = _transformer_bench(tmp_path / 'local', False)
    assert _bytes_of_the_arrays(local.project / 'firmware') > 2 * 1024 * 1024
    assert '    static ' in _step(auto.project / 'firmware')
    assert '    static ' not in _step(local.project / 'firmware')

    run, out = _run_under(auto, tmp_path, 'auto_small_stack', 1024)
    assert run.returncode == 0, (run.returncode, run.stderr[-500:])
    result = auto.check('keras', tier='table', epochs=1, seed=1)
    assert result['passed'], result['tensors']
    assert all(item['update'] > 0 for item in result['tensors'].values())

    # without static storage the same model does not run on that stack, and with room for it it computes the same weights
    failed, _ = _run_under(local, tmp_path, 'local_small_stack', 1024)
    assert failed.returncode != 0
    roomy, local_out = _run_under(local, tmp_path, 'local_default_stack', STACK_KIB)
    assert roomy.returncode == 0, (roomy.returncode, roomy.stderr[-500:])
    _same_weights(auto, out, local, local_out)


def test_forced_static_storage_computes_the_same_in_io_stream(tmp_path):
    compiler()
    benches = {}
    for static in (True, False):
        keras.utils.set_random_seed(5)
        model = _tokens(64)
        rng = np.random.default_rng(7)
        x = np.round(rng.uniform(-1, 1, (8, 64 * 4)) * 64) / 64
        y = np.round(rng.uniform(-0.5, 0.5, (8, 64 * 2)) * 64) / 64

        def edit(config, static=static):
            config['Model']['StaticStorage'] = static

        benches[static] = Bench(tmp_path / str(static), model, x, y, OPTIMIZER, batch_size=4, edit=edit, io_type='io_stream')
    assert '    static ' in _step(benches[True].project / 'firmware')
    outs = {static: bench.run('train', epochs=3, seed=2)[1] for static, bench in benches.items()}
    _same_weights(benches[True], outs[True], benches[False], outs[False])
