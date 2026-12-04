"""Helpers shared by the trainable tests: build and run C++ with the host g++ (no vendor tool)."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / 'hls4ml' / 'templates'
TRAINABLE = TEMPLATES / 'trainable'
AP_TYPES = TEMPLATES / 'vivado' / 'ap_types'


def compiler():
    """The C++ compiler of the environment, named by CXX; tests that build C++ are skipped when it is not set.

    The tests never look for a compiler themselves: which gcc and which libraries to use is part of the environment that
    is configured for the toolchain, not something to guess here.
    """
    cxx = os.environ.get('CXX')
    if not cxx:
        pytest.skip('set CXX to the C++ compiler of your environment to run the tests that build C++')
    return cxx


def run_cpp(tmp_path, source, flags=(), name='probe'):
    """Compile ``source`` with the trainable and ap_types include paths, run it, return its stdout."""
    cpp = Path(tmp_path) / f'{name}.cpp'
    exe = Path(tmp_path) / name
    cpp.write_text(source)
    cmd = [
        compiler(),
        '-std=c++14',
        '-O1',
        '-I',
        str(TRAINABLE),
        '-I',
        str(AP_TYPES),
        '-I',
        str(TEMPLATES / 'vivado'),
        *flags,
    ]
    cmd += [str(cpp), '-o', str(exe)]
    build = subprocess.run(cmd, capture_output=True, text=True)
    assert build.returncode == 0, build.stderr[-3000:]
    run = subprocess.run([str(exe)], capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0, run.stderr[-3000:]
    return run.stdout


def run_cpp_in_project(firmware, tmp_path, source, flags=(), name='probe'):
    """Compile ``source`` against the ``firmware`` directory of a written project (its headers and its ap_types), run it and
    return its stdout: for tests of a kernel with the configuration structs hls4ml generated."""
    cpp = Path(tmp_path) / f'{name}.cpp'
    exe = Path(tmp_path) / name
    cpp.write_text(source)
    cmd = [
        compiler(),
        '-std=c++14',
        '-O1',
        '-I',
        str(firmware),
        '-I',
        str(firmware / 'ap_types'),
        *flags,
        str(cpp),
        '-o',
        str(exe),
    ]
    build = subprocess.run(cmd, capture_output=True, text=True)
    assert build.returncode == 0, build.stderr[-3000:]
    run = subprocess.run([str(exe)], capture_output=True, text=True, cwd=firmware)  # the weights are read from weights/
    assert run.returncode == 0, run.stderr[-3000:]
    return run.stdout


def convert(model, hls_config, out_dir, backend='Vivado', io_type='io_parallel', **kwargs):
    """Convert a Keras model with hls4ml and return the ModelGraph (not yet written)."""
    import hls4ml

    return hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=hls_config,
        output_dir=str(out_dir),
        backend=backend,
        io_type=io_type,
        part='xcvu9p-flga2577-2-e',
        **kwargs,
    )


def _content(path):
    """The bytes of a file that identify it; a .keras archive holds a save date, so only its model config counts."""
    if path.suffix == '.keras':
        import zipfile

        with zipfile.ZipFile(path) as archive:
            return archive.read('config.json')
    return path.read_bytes()


def file_hashes(directory, ignore=()):
    """Map relative path -> md5 of every file under a directory (see ``_content``)."""
    import hashlib

    base = Path(directory)
    return {
        str(path.relative_to(base)): hashlib.md5(_content(path)).hexdigest()
        for path in sorted(base.rglob('*'))
        if path.is_file() and path.name not in ignore
    }


@pytest.fixture
def fake_dense_kind():
    """A backward kind serving Dense and Activation, for writer tests that do not need real kernels."""
    from hls4ml.trainable import kinds

    saved = list(kinds.KINDS)

    class FakeDense(kinds.BackwardKind):
        name = 'fake_dense'
        classes = ('Dense', 'Activation', 'Softmax')

        def backward_call(self, layer, context):
            return [f'// {layer.name}: no kernel (a stand-in for tests of the writer)']

    kinds.register(FakeDense)
    yield
    kinds.KINDS[:] = saved


def training_driver(hls_model, x, y, steps, batch_size):
    """A program that loads the weights, runs ``train_step`` over the samples in ``steps`` (a list of (index, train))
    and prints, for every call, the loss and the output, then every weight array. Works for io_parallel and io_stream:
    train_step takes arrays of scalars (``train_in_t``, ``train_out_t``) in both."""
    input_size = hls_model.get_input_variables()[0].size()
    output_size = hls_model.get_output_variables()[0].size()
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    calls = []
    for position, (index, training) in enumerate(steps):
        update = 'true' if training and (position + 1) % batch_size == 0 else 'false'
        n_in, n_out = len(x[index]), len(y[index])
        calls.append(
            f'    {{ double x_in[{n_in}] = {{{values(x[index])}}};\n'
            f'      double y_in[{n_out}] = {{{values(y[index])}}};\n'
            f'      for (int i = 0; i < {n_in}; i++) sample[i] = x_in[i];\n'
            f'      for (int j = 0; j < {n_out}; j++) truth[j] = y_in[j];\n'
            f'      train_step(sample, truth, prediction, loss, {str(training).lower()}, {update}, hyper);\n'
            f'      printf("loss %.10f\\n", (double)loss);\n'
            f'      for (int j = 0; j < {n_out}; j++) printf("out %.10f\\n", (double)prediction[j]); }}'
        )
    dumps = ''.join(
        f'for (int i = 0; i < {w.data_length}; i++) printf("{w.name} %.10f\\n", (double){w.name}[i]);\n'
        for w in hls_model.get_weight_variables()
    )
    return (
        '#include <cstdio>\n#include "training/trainable_top.h"\nint main() {\n'
        '    load_initial_weights();\n'
        f'    train_in_t sample[{input_size}];\n'
        f'    train_out_t prediction[{output_size}];\n'
        '    loss_config::truth_t truth[loss_config::n_out];\n'
        '    loss_config::loss_t loss;\n'
        '    autograd::Hyper<opt_scalar_t> hyper = default_hyper();\n' + '\n'.join(calls) + '\n' + dumps + '}\n'
    )
