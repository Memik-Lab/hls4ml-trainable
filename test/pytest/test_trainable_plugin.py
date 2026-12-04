"""INF-PLUGIN: the plugin loads through the hls4ml.backends entry point and replaces nothing for plain models."""

from importlib import metadata
from pathlib import Path

import tomllib

import hls4ml

ROOT = Path(__file__).resolve().parents[2]


def test_pyproject_declares_the_entry_point():
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    assert project['entry-points']['hls4ml.backends']['trainable'] == 'hls4ml.trainable:register'


def test_entry_point_is_installed_for_this_checkout():
    points = [ep for ep in metadata.entry_points(group='hls4ml.backends') if ep.name == 'trainable']
    assert len(points) == 1, 'run pip install --no-deps --no-build-isolation -e . after changing pyproject.toml'
    assert points[0].value == 'hls4ml.trainable:register'


def test_plugin_is_loaded_from_this_checkout():
    import hls4ml.trainable

    assert Path(hls4ml.trainable.__file__).resolve().is_relative_to(ROOT)
    assert hls4ml.trainable.REGISTERED is True


def test_only_the_vivado_and_vitis_writers_are_replaced():
    from hls4ml.writer.vitis_writer import VitisWriter
    from hls4ml.writer.vivado_writer import VivadoWriter

    vivado_writer = hls4ml.backends.get_backend('Vivado').writer
    assert isinstance(vivado_writer, VivadoWriter) and type(vivado_writer).__module__ == 'hls4ml.trainable.writer'
    vitis_writer = hls4ml.backends.get_backend('Vitis').writer
    assert isinstance(vitis_writer, VitisWriter) and type(vitis_writer).__module__ == 'hls4ml.trainable.writer'
    # the other backends (VitisUnified, Catapult, Altera, XLS, ...) keep their own writers
    for name in hls4ml.backends.get_available_backends():
        if name.lower() not in ('vivado', 'vitis'):
            assert not type(hls4ml.backends.get_backend(name).writer).__module__.startswith('hls4ml.trainable'), name
