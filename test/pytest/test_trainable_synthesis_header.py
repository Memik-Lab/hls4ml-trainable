"""The generated training header is parsed by HLS synthesis, which defines ``__SYNTHESIS__``.

``trainable_weights.h`` holds ``load_initial_weights()``, which the test bench calls to start from the weights written next
to the project. It reads text files with ``nnet::load_weights_from_txt``, which ``nnet_helpers.h`` declares outside synthesis
only: under ``__SYNTHESIS__`` the inline function did not parse, and Vitis HLS stopped on the training top
(``no member named 'load_weights_from_txt' in namespace 'nnet'``) before any synthesis. The function is a test-bench
function that the top never calls, so it is left out of what synthesis reads; outside synthesis (csim, the host test bench,
every other test of the suite) the header is as it was.
"""

import subprocess

import keras
import numpy as np
import pytest
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg


def _project(tmp_path, quantized=False):
    inp = keras.Input((4,), name='x')
    out = keras.layers.Dense(2, name='out')(keras.layers.Dense(3, activation='relu', name='hid')(inp))
    model = keras.Model(inp, out)
    config = tcfg.config_from_keras_model(
        model, optimizer='SGD', loss='mse', batch_size=1, default_precision='fixed<16,6>', backend='Vitis'
    )
    hls_model = convert(model, config, tmp_path / 'prj', backend='Vitis')
    hls_model.write()
    return tmp_path / 'prj' / 'firmware'


def _conditions_at(text, needle):
    """The preprocessor conditions that are open at the first line of ``text`` that contains ``needle``."""
    stack = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(('#if', '#ifdef', '#ifndef')):
            stack.append(stripped)
        elif stripped.startswith('#endif'):
            stack.pop()
        elif needle in line:
            return list(stack)
    raise AssertionError(f'{needle!r} not in the text')


def test_the_loader_of_the_test_bench_is_left_out_of_what_synthesis_reads(tmp_path):
    """The open-source ap_types refuse to be included under __SYNTHESIS__, so the host compiler cannot parse the header as
    the tool does; the condition is read from the text, with the nesting of the preprocessor."""
    text = (_project(tmp_path) / 'training' / 'trainable_weights.h').read_text()
    conditions = _conditions_at(text, 'inline void load_initial_weights()')
    assert '#ifndef __SYNTHESIS__' in conditions, conditions
    assert 'nnet::load_weights_from_txt' in text  # the loader is still generated: the test bench needs it


def test_the_header_is_unchanged_outside_synthesis(tmp_path):
    """The training top still parses with the host compiler, and the guard is the only difference to the header."""
    firmware = _project(tmp_path)
    unit = tmp_path / 'unit.cpp'
    unit.write_text('#include "training/trainable_top.h"\n')
    result = subprocess.run(
        [
            compiler(),
            '-std=c++14',
            '-fsyntax-only',
            '-Wno-unknown-pragmas',
            '-I',
            str(firmware),
            '-I',
            str(firmware / 'ap_types'),
            str(unit),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-1500:]


def test_the_test_bench_still_loads_the_weights(tmp_path):
    """Outside synthesis a program that calls the loader, as the training drivers of the suite do, still builds and runs."""
    firmware = _project(tmp_path)
    source = tmp_path / 'load.cpp'
    source.write_text(
        '#include <cstdio>\n#include "training/trainable_top.h"\n'
        'int main() { load_initial_weights(); std::printf("loaded\\n"); }\n'
    )
    exe = tmp_path / 'load'
    build = subprocess.run(
        [compiler(), '-std=c++14', '-I', str(firmware), '-I', str(firmware / 'ap_types'), str(source), '-o', str(exe)],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr[-1500:]
    run = subprocess.run([str(exe)], capture_output=True, text=True, cwd=firmware)
    assert run.returncode == 0 and run.stdout.strip() == 'loaded', run.stderr[-500:]


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_both_writers_guard_the_loader(tmp_path, backend):
    inp = keras.Input((4,), name='x')
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(inp))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=1, backend=backend)
    model.get_layer('out').set_weights([np.ones((4, 2)) / 8, np.zeros(2)])
    convert(model, config, tmp_path / 'prj', backend=backend).write()
    text = (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_weights.h').read_text()
    assert '#ifndef __SYNTHESIS__' in _conditions_at(text, 'inline void load_initial_weights()')
