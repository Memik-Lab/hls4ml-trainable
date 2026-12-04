"""HAR-STOCKEQ: a project of a model that is not trained is the very project that hls4ml without the plugin writes.

``test_trainable_writer_gate.py`` swaps only the writer inside a process that has the plugin: the passes and flows are the
plugin's in both runs. Here the stock side is a process that really has no plugin: the pinned upstream commit (the tag
``trainable-base-e665fdcb5``, exported with ``git archive``) on PYTHONPATH of a subprocess, where ``hls4ml.trainable``
does not exist and the plugin entry point therefore fails to load. The same Keras model file is converted and written by
both, with the same configuration, for the Vivado and the Vitis backend and for io_parallel and io_stream, and every file
of the two projects is compared. Only the files that carry a time stamp are left out: ``hls4ml_config.yml``,
``build_lib.sh`` and, inside ``keras_model.keras``, ``metadata.json`` (the save date). A control shows that the
comparison can see the plugin: a trainable configuration of the same model does not give the stock project.
"""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import textwrap
import zipfile
from pathlib import Path

import keras
import pytest

import hls4ml
from hls4ml.utils import config_from_keras_model

ROOT = Path(__file__).resolve().parents[2]
BASE = 'trainable-base-e665fdcb5'
STAMPED = ('hls4ml_config.yml', 'build_lib.sh')

# what the stock process runs: convert and write one model, and say what kind of process it is
STOCK_SCRIPT = textwrap.dedent(
    """
    import json, sys
    import keras
    import hls4ml
    from hls4ml.utils import config_from_keras_model

    model_file, io_type, output_dir, backend = sys.argv[1:5]
    try:
        import hls4ml.trainable
        plugin = True
    except ImportError:
        plugin = False
    model = keras.models.load_model(model_file)
    config = config_from_keras_model(model, granularity='name')
    graph = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type, part='xcvu9p-flga2577-2-e'
    )
    graph.write()
    writer = hls4ml.backends.get_backend(backend).writer
    print(json.dumps({'plugin': plugin, 'writer': type(writer).__module__, 'hls4ml': hls4ml.__file__}))
    """
)


def _dense():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(6, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


def _cnn_bn():
    inp = keras.Input((6, 6, 2), name='x')
    h = keras.layers.Conv2D(3, 3, name='conv')(inp)
    h = keras.layers.BatchNormalization(name='bn')(h)
    h = keras.layers.Activation('relu', name='act')(h)
    h = keras.layers.GlobalAveragePooling2D(name='gap')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _tokens_ln():
    # the layers whose forward kernel or template the plugin replaces in a trainable model: a plain model keeps upstream's
    inp = keras.Input((6, 4), name='x')
    h = keras.layers.Dense(8, name='tok')(inp)
    h = keras.layers.LayerNormalization(epsilon=2e-3, name='ln')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def _gelu_swish():
    inp = keras.Input((4,), name='x')
    h = keras.layers.Activation('gelu', name='gelu')(keras.layers.Dense(6, name='hid')(inp))
    h = keras.layers.Activation('swish', name='swish')(keras.layers.Dense(5, name='hid2')(h))
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


MODELS = {'dense': _dense, 'cnn_bn': _cnn_bn, 'tokens_ln': _tokens_ln, 'gelu_swish': _gelu_swish}


def _content(path):
    """The bytes a file is compared by; a .keras archive by all its members except the one with the save date."""
    if path.suffix == '.keras':
        with zipfile.ZipFile(path) as archive:
            members = {
                name: hashlib.md5(archive.read(name)).hexdigest() for name in archive.namelist() if name != 'metadata.json'
            }
        return json.dumps(members, sort_keys=True).encode()
    return path.read_bytes()


def _hashes(directory):
    base = Path(directory)
    return {
        str(path.relative_to(base)): hashlib.md5(_content(path)).hexdigest()
        for path in sorted(base.rglob('*'))
        if path.is_file() and path.name not in STAMPED
    }


@pytest.fixture(scope='module')
def stock_tree(tmp_path_factory):
    """The pinned upstream commit as a directory of its own (with the generated version file hls4ml needs)."""
    if subprocess.run(['git', 'rev-parse', '--verify', '--quiet', BASE], capture_output=True, cwd=ROOT).returncode != 0:
        pytest.skip(f'tag {BASE} is not in this checkout')
    target = tmp_path_factory.mktemp('stock')
    archive = subprocess.run(['git', 'archive', '--format=tar', BASE], capture_output=True, cwd=ROOT, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter='data')
    version = ROOT / 'hls4ml' / '_version.py'
    if not version.exists():
        pytest.skip('hls4ml/_version.py (generated by the installation) is missing')
    (target / 'hls4ml' / '_version.py').write_bytes(version.read_bytes())
    assert not (target / 'hls4ml' / 'trainable').exists()
    return target


def _stock_project(tmp_path, stock_tree, model, io_type, backend='Vivado'):
    """Write the project of ``model`` with hls4ml without the plugin; return its directory."""
    model_file = tmp_path / 'model.keras'
    model.save(model_file)
    stock_dir = tmp_path / 'stock_project'
    run = subprocess.run(
        [sys.executable, '-c', STOCK_SCRIPT, str(model_file), io_type, str(stock_dir), backend],
        capture_output=True,
        text=True,
        cwd=stock_tree,
        env={'PYTHONPATH': str(stock_tree), 'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path), 'KERAS_BACKEND': 'tensorflow'},
    )
    assert run.returncode == 0, run.stderr[-3000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    # a process without the plugin
    assert report['plugin'] is False and report['writer'] == f'hls4ml.writer.{backend.lower()}_writer'
    assert Path(report['hls4ml']).is_relative_to(stock_tree)
    return stock_dir


def _plugin_project(tmp_path, model, io_type, hls_config=None, backend='Vivado'):
    """Write the project of ``model`` in this process (with the plugin) from the same model file."""
    loaded = keras.models.load_model(tmp_path / 'model.keras')
    graph = hls4ml.converters.convert_from_keras_model(
        loaded,
        hls_config=hls_config or config_from_keras_model(loaded, granularity='name'),
        output_dir=str(tmp_path / 'plugin_project'),
        backend=backend,
        io_type=io_type,
        part='xcvu9p-flga2577-2-e',
    )
    graph.write()
    assert type(hls4ml.backends.get_backend(backend).writer).__module__ == 'hls4ml.trainable.writer'  # with the plugin
    return tmp_path / 'plugin_project'


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('name', sorted(MODELS))
def test_a_plain_project_equals_the_project_of_hls4ml_without_the_plugin(tmp_path, stock_tree, name, io_type, backend):
    keras.utils.set_random_seed(0)
    model = MODELS[name]()
    stock_dir = _stock_project(tmp_path, stock_tree, model, io_type, backend)
    ours, stock = _hashes(_plugin_project(tmp_path, model, io_type, backend=backend)), _hashes(stock_dir)
    assert sorted(ours) == sorted(stock)
    assert [path for path in ours if ours[path] != stock[path]] == []


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_control_a_trainable_project_is_not_the_stock_project(tmp_path, stock_tree, backend):
    from hls4ml.trainable import config as tcfg

    keras.utils.set_random_seed(0)
    model = _dense()
    stock = _hashes(_stock_project(tmp_path, stock_tree, model, 'io_parallel', backend))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    ours = _hashes(_plugin_project(tmp_path, model, 'io_parallel', hls_config=config, backend=backend))
    assert set(ours) > set(stock)  # the training files are added
    assert any(ours[path] != stock[path] for path in stock)  # and the forward project differs too (wider default types)
