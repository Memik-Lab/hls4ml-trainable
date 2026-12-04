"""INF-BUILD: building the training firmware with the host C++ compiler of the environment (CXX), no vendor tool."""

import os
import stat
import subprocess

import keras
import numpy as np
import pytest
from trainable_utils import compiler, convert, run_cpp, training_driver  # noqa: F401

from hls4ml.trainable import build
from hls4ml.trainable import config as tcfg


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


def _project(tmp_path, with_driver=True):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer={'name': 'SGD', 'learning_rate': 0.125}, loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    hls_model.write()
    if with_driver:
        rng = np.random.default_rng(0)
        x, y = np.round(rng.uniform(-1, 1, (4, 4)) * 256) / 256, rng.uniform(-1, 1, (4, 2))
        steps = [(i, True) for i in range(4)] + [(i, False) for i in range(4)]
        (tmp_path / 'prj' / 'myproject_train.cpp').write_text(training_driver(hls_model, x, y, steps, 2))
    return tmp_path / 'prj'


def _run(exe, cwd):
    result = subprocess.run([str(exe)], capture_output=True, text=True, cwd=cwd)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def test_the_build_script_is_written_and_names_no_compiler(tmp_path):
    project = _project(tmp_path, with_driver=False)
    script = project / 'build_train.sh'
    assert script.stat().st_mode & stat.S_IXUSR
    text = script.read_text()
    assert '${CXX:?' in text  # the compiler is the one of the environment, or the script stops
    assert 'g++' not in text and 'gcc' not in text and 'clang' not in text


def test_the_script_and_the_python_build_make_the_same_program(tmp_path):
    compiler()
    project = _project(tmp_path)
    exe_python = build.build(project)
    subprocess.run(['bash', str(project / 'build_train.sh')], check=True, cwd=project, capture_output=True)
    exe_script = project / 'myproject_train'
    assert exe_python == exe_script  # both write the same file; the second run replaced the first
    output = _run(exe_script, project)
    assert output.count('loss') == 8 and 'w2 ' in output


@pytest.mark.parametrize('level', ['-O0', '-O1', '-O2', '-O3'])
def test_outputs_do_not_depend_on_the_optimization_level(tmp_path, level):
    compiler()
    project = _project(tmp_path)
    reference = _run(build.build(project, opt_level='-O0', exe='reference'), project)
    assert _run(build.build(project, opt_level=level, exe='candidate'), project) == reference


def test_the_build_needs_the_compiler_of_the_environment(tmp_path, monkeypatch):
    project = _project(tmp_path)
    monkeypatch.delenv('CXX', raising=False)
    with pytest.raises(build.BuildError, match='CXX') as error:
        build.build(project)
    assert 'g++' not in str(error.value)
    assert os.environ.get('CXX') is None  # nothing was set or searched for
