"""INF-BUILD: building the training test bench with the host C++ compiler, without any vendor tool.

The compiler is the one of the environment the project is run in (``CXX``, which you set): this code never looks
for a compiler and never names one. A trainable project gets a ``build_train.sh`` with the same command that ``build``
runs; both compile ``<project>_train.cpp`` (the test bench, written by its own feature) with the firmware and the bundled
``ap_types`` on the include path and ``WEIGHTS_DIR`` pointing at the project's weight files.
"""

import os
import subprocess
from pathlib import Path

from hls4ml.trainable.writer import training_step

STANDARD = '-std=c++14'
DEFAULT_OPT_LEVEL = '-O2'
INCLUDES = ('firmware', 'firmware/ap_types')

NO_COMPILER = 'CXX is not set: set it to the C++ compiler of your environment; this code does not look for a compiler'


class BuildError(RuntimeError):
    """The training firmware cannot be built."""


def cxx():
    compiler = os.environ.get('CXX')
    if not compiler:
        raise BuildError(NO_COMPILER)
    return compiler


def command(project_dir, project='myproject', exe=None, opt_level=DEFAULT_OPT_LEVEL):
    """The compile command (a list) for ``<project>_train.cpp`` in ``project_dir``; run it from ``project_dir``."""
    weights = Path(project_dir).resolve() / 'firmware' / 'weights'
    command = [cxx(), STANDARD, opt_level]
    for include in INCLUDES:
        command += ['-I', include]
    return [*command, f'-DWEIGHTS_DIR="{weights}"', f'{project}_train.cpp', '-o', exe or f'{project}_train']


def build(project_dir, project='myproject', exe=None, opt_level=DEFAULT_OPT_LEVEL):
    """Compile the test bench of a written project; return the path of the executable."""
    project_dir = Path(project_dir)
    source = project_dir / f'{project}_train.cpp'
    if not source.exists():
        raise BuildError(f'{source} does not exist: the test bench has not been written')
    result = subprocess.run(command(project_dir, project, exe, opt_level), cwd=project_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise BuildError(f'building {source.name} failed:\n{result.stderr[-3000:]}')
    return project_dir / (exe or f'{project}_train')


def script_text(project):
    includes = ' '.join(f'-I {include}' for include in INCLUDES)
    compile_line = (
        f'${{CXX}} {STANDARD} ${{1:-{DEFAULT_OPT_LEVEL}}} {includes} '
        f'-DWEIGHTS_DIR="\\"${{BASEDIR}}/firmware/weights\\"" {project}_train.cpp -o {project}_train'
    )
    return '\n'.join(
        [
            '#!/bin/bash',
            f'# Builds {project}_train, the training test bench, with the C++ compiler of the environment (CXX).',
            '# Usage: ./build_train.sh [-O2]',
            'set -e',
            f': "${{CXX:?{NO_COMPILER}}}"',
            'cd "$(dirname "$0")"',
            'BASEDIR="$(pwd)"',
            compile_line,
            '',
        ]
    )


@training_step
def write_build_script(writer, model, training):
    """build_train.sh, next to the project's other build scripts."""
    path = Path(model.config.get_output_dir()) / 'build_train.sh'
    path.write_text(script_text(model.config.get_project_name()))
    path.chmod(0o755)
