"""VITIS: training under the Vitis backend: the writer, the project, the strategies that cannot be trained, trained networks.

The Vitis backend is the Vivado backend with a few forward kernel overrides (convolution, pooling, dense streaming, the fused
dense strategy) and its own build scripts. The training kernels are backend-independent C++ on the same ap_types, so the
plugin side is a writer for Vitis that runs the same training steps; the host g++ csim needs no vendor tool, as for Vivado.
"""

import filecmp
import tarfile
from pathlib import Path

import keras
import numpy as np
import pytest
from test_trainable_integration_m4 import SIDE, _images
from test_trainable_integration_m4 import _model as _residual_model
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_references import fold_batch_normalization
from trainable_utils import compiler, convert

import hls4ml
from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

BACKENDS = ['Vivado', 'Vitis']


def _mlp():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Dense(5, activation='relu', name='hid')(inp)))


def _write(tmp_path, backend, edit=None, io_type='io_parallel', model=None):
    model = model or _mlp()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    if edit:
        edit(config)
    hls_model = convert(model, config, tmp_path / 'prj', backend=backend, io_type=io_type)
    hls_model.write()
    return hls_model, tmp_path / 'prj'


def test_a_vitis_project_has_its_own_files_and_the_training_files(tmp_path):
    _, project = _write(tmp_path, 'Vitis')
    firmware = project / 'firmware'
    assert (firmware / 'nnet_utils' / 'nnet_dense_fused.h').exists()  # a header only the Vitis backend writes
    stock_script = Path(hls4ml.__file__).parent / 'templates' / 'vitis' / 'build_prj.tcl'
    assert (project / 'build_prj.tcl').read_bytes() == stock_script.read_bytes()  # the Vitis script, not the Vivado one
    for name in ('training/trainable_top.h', 'autograd/dense_backprop.h', 'bench/bench.h', 'losses/mse.h'):
        assert (firmware / name).exists(), name
    assert (project / 'build_train.sh').exists() and (project / 'myproject_train.cpp').exists()


@pytest.mark.parametrize('backend', BACKENDS)
def test_the_tarball_of_a_trainable_project_holds_the_training_files(tmp_path, backend):
    model = _mlp()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    convert(model, config, tmp_path / 'prj', backend=backend, write_tar=True).write()
    with tarfile.open(str(tmp_path / 'prj') + '.tar.gz') as archive:
        names = archive.getnames()
    assert any(name.endswith('training/trainable_top.h') for name in names)
    assert any(name.endswith('autograd/dense_backprop.h') for name in names)


# strategies whose forward does not read the weight arrays as the kernels train them
# (backend, strategy, reuse factor, io type); the fused strategy needs io_parallel, a reuse factor above 1 and a Dense chain
UNTRAINABLE = [
    ('Vivado', 'resource_unrolled', 2, 'io_stream'),
    ('Vitis', 'resource_unrolled', 2, 'io_stream'),
    ('Vitis', 'fused', 2, 'io_parallel'),
]
WORDS = {'resource_unrolled': 'unrolled', 'fused': 'fused', 'distributed_arithmetic': 'distributed arithmetic'}


def _refused(tmp_path, hls_model, word):
    with pytest.raises(BackwardSupportError, match=f'(hid|out).*{word}'):
        plan_backward(hls_model)
    with pytest.raises(BackwardSupportError, match='hid|out'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()  # nothing of the training project was written


@pytest.mark.parametrize('backend,strategy,reuse,io_type', UNTRAINABLE)
def test_a_strategy_that_bakes_in_or_relays_the_weights_is_refused_before_any_file_is_written(
    tmp_path, backend, strategy, reuse, io_type
):
    model = _mlp()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    for name in ('hid', 'out'):  # a fused chain is two Dense layers; an unfused layer would be given another strategy
        config['LayerName'][name]['Strategy'] = strategy
        config['LayerName'][name]['ReuseFactor'] = reuse
    _refused(tmp_path, convert(model, config, tmp_path / 'prj', backend=backend, io_type=io_type), WORDS[strategy])


@pytest.mark.parametrize('backend', BACKENDS)
def test_distributed_arithmetic_is_refused_too(tmp_path, backend):
    # hls4ml needs the alkaid package to convert such a layer (not installed here): the strategy is set by hand
    model = _mlp()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj', backend=backend)
    next(layer for layer in hls_model.get_layers() if layer.name == 'hid').set_attr('strategy', 'distributed_arithmetic')
    _refused(tmp_path, hls_model, WORDS['distributed_arithmetic'])


def _data(rng, n, width_in, width_out):
    x = np.round(rng.uniform(-1, 1, (n, width_in)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (width_in, width_out)) * 0.4))


@pytest.fixture(scope='module')
def mlp_benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(8)
    rng = np.random.default_rng(8)
    x, y = _data(rng, 16, 4, 2)
    model = _mlp()
    root = tmp_path_factory.mktemp('vitis_mlp')
    return {
        (backend, io_type): Bench(
            root / backend / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': 2**-4},
            batch_size=4,
            io_type=io_type,
            backend=backend,
        )
        for backend in BACKENDS
        for io_type in ('io_parallel', 'io_stream')
    }


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_vitis_network_trains_like_keras(mlp_benches, io_type):
    result = mlp_benches[('Vitis', io_type)].check(f'keras_{io_type}', tier='wide', epochs=5, seed=2)
    assert result['passed'], result['tensors']
    assert all(item['update'] > 0 for item in result['tensors'].values())


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_vitis_and_vivado_backends_train_to_the_same_bits(mlp_benches, io_type):
    out = {backend: mlp_benches[(backend, io_type)].run('same', epochs=5, seed=2)[1] for backend in BACKENDS}
    for path in sorted((out['Vivado'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['Vitis'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['Vivado'] / 'loss.txt', out['Vitis'] / 'loss.txt', shallow=False)


def test_vitis_io_stream_equals_vitis_io_parallel(mlp_benches):
    out = {
        io_type: mlp_benches[('Vitis', io_type)].run('equal', epochs=5, seed=2)[1]
        for io_type in ('io_parallel', 'io_stream')
    }
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name


@pytest.fixture(scope='module')
def residual_benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(11)
    rng = np.random.default_rng(11)
    x, y = _images(rng, 24)
    heldout = _images(rng, 12)
    model = _residual_model()
    reference = fold_batch_normalization(model, seed=4, dtype='float64')
    root = tmp_path_factory.mktemp('vitis_residual')
    return {
        io_type: Bench(
            root / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': 2**-5},
            batch_size=4,
            heldout=heldout,
            io_type=io_type,
            reference=reference,
            backend='Vitis',
        )
        for io_type in ('io_parallel', 'io_stream')
    }


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_residual_network_with_batchnorm_trains_like_keras_under_vitis(residual_benches, io_type):
    result = residual_benches[io_type].check(f'keras_{io_type}', tier='wide', epochs=4, seed=3)
    assert result['passed'], result['tensors']
    assert result['max_ratio'] < TIERS['wide']
    assert len(result['tensors']) == 26 and SIDE == 8  # all the weights of INT-M4's network were compared


def test_the_residual_network_trains_in_vitis_io_stream_bit_for_bit_like_io_parallel(residual_benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in residual_benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    for name in ('loss.txt', 'heldout.txt', 'order.txt'):
        assert filecmp.cmp(out['io_parallel'] / name, out['io_stream'] / name, shallow=False), name


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_resource_strategy_trains_like_keras_under_vitis(tmp_path, io_type):
    compiler()
    keras.utils.set_random_seed(9)
    rng = np.random.default_rng(9)
    x, y = _data(rng, 8, 4, 2)

    def resource(config):
        config['Model']['Strategy'] = 'Resource'
        config['Model']['ReuseFactor'] = 2

    bench = Bench(
        tmp_path,
        _mlp(),
        x,
        y,
        {'name': 'SGD', 'learning_rate': 2**-4},
        batch_size=4,
        edit=resource,
        io_type=io_type,
        backend='Vitis',
    )
    text = (bench.project / 'firmware' / 'training' / 'trainable_parameters.h').read_text()
    assert 'weights_transposed = true' in text  # the weights are stored (n_out, n_in) and the kernels read them so
    result = bench.check('resource', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']


@pytest.mark.parametrize('implementation', ['LineBuffer', 'Encoded'])
def test_both_stream_convolution_implementations_train_like_keras_under_vitis(tmp_path, implementation):
    compiler()
    keras.utils.set_random_seed(10)
    inp = keras.Input((6, 6, 2), name='x')
    h = keras.layers.Conv2D(3, 3, activation='relu', name='conv')(inp)
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))
    rng = np.random.default_rng(10)
    x, y = _data(rng, 8, 6 * 6 * 2, 2)

    def edit(config):
        config['Model']['ConvImplementation'] = implementation

    bench = Bench(
        tmp_path,
        model,
        x,
        y,
        {'name': 'SGD', 'learning_rate': 2**-5},
        batch_size=4,
        edit=edit,
        io_type='io_stream',
        backend='Vitis',
    )
    result = bench.check('conv', tier='wide', epochs=3, seed=1)
    assert result['passed'], result['tensors']
