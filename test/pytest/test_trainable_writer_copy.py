"""INF-WRITER-COPY: the training headers are copied into the firmware directory of trainable projects, and only of those."""

import subprocess

import keras
import pytest
from trainable_utils import AP_TYPES, TRAINABLE, compiler, convert, fake_dense_kind  # noqa: F401

from hls4ml.trainable import config as tcfg
from hls4ml.utils import config_from_keras_model


def _build():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Dense(3, name='dense')(inp))


MODEL = _build()
KERNEL_DIRS = ('autograd', 'nnet_utils')  # nnet_utils also holds upstream's headers: only ours are checked by name


def _write(tmp_path, trainable):
    if trainable:
        config = tcfg.config_from_keras_model(MODEL, optimizer='SGD', loss='mse', batch_size=2)
    else:
        config = config_from_keras_model(MODEL, granularity='name')
    convert(MODEL, config, tmp_path / 'prj').write()
    return tmp_path / 'prj' / 'firmware'


@pytest.mark.usefixtures('fake_dense_kind')
def test_trainable_projects_get_the_kernel_headers(tmp_path):
    firmware = _write(tmp_path, trainable=True)
    for directory in KERNEL_DIRS:
        sources = sorted((TRAINABLE / directory).glob('*.h'))
        assert sources, f'no headers in templates/trainable/{directory}'
        for source in sources:
            assert (firmware / directory / source.name).read_bytes() == source.read_bytes()


def test_plain_projects_get_none(tmp_path):
    firmware = _write(tmp_path, trainable=False)
    for directory in KERNEL_DIRS:
        assert not any((firmware / directory / source.name).exists() for source in (TRAINABLE / directory).glob('*.h'))


@pytest.mark.usefixtures('fake_dense_kind')
def test_every_copied_header_compiles_on_its_own_from_the_project(tmp_path):
    firmware = _write(tmp_path, trainable=True)
    headers = sorted(
        path.relative_to(firmware)
        for directory in KERNEL_DIRS
        for path in (firmware / directory).glob('*.h')
        if (TRAINABLE / directory / path.name).exists()  # ours, not upstream's
    )
    probe = tmp_path / 'probe.cpp'
    probe.write_text(''.join(f'#include "{header}"\n' for header in headers) + 'int main() { return 0; }\n')
    build = subprocess.run(
        [compiler(), '-std=c++14', '-I', str(firmware), '-I', str(firmware / 'ap_types'), '-fsyntax-only', str(probe)],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr[-3000:]
    assert AP_TYPES.exists()
