"""STREAM-SAVE-ACT and INF-WRITER-TOP-S: the training step of an io_stream project, equal to io_parallel's."""

import keras
import numpy as np
from trainable_oracle import assert_close, train, weights_of
from trainable_utils import compiler, convert, run_cpp, training_driver

from hls4ml.trainable import config as tcfg

LR = 0.125


def _chain():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


def _project(tmp_path, io_type, model, batch_size=2):
    config = tcfg.config_from_keras_model(
        model, optimizer={'name': 'SGD', 'learning_rate': LR}, loss='mse', batch_size=batch_size
    )
    hls_model = convert(model, config, tmp_path / io_type, io_type=io_type)
    hls_model.write()
    return hls_model, tmp_path / io_type / 'firmware'


def _samples(seed, n, n_in=4, n_out=2):
    rng = np.random.default_rng(seed)
    return np.round(rng.uniform(-1, 1, (n, n_in)) * 256) / 256, rng.uniform(-1, 1, (n, n_out))


def _run(tmp_path, hls_model, firmware, x, y, steps, batch_size=2):
    source = training_driver(hls_model, x, y, steps, batch_size)
    flags = ['-I', str(firmware), f'-DWEIGHTS_DIR="{firmware / "weights"}"']
    return run_cpp(tmp_path, source, flags=flags, name=f'run_{firmware.parent.name}')


def _weights(output, hls_model, model):
    index = {layer.name: layer.index for layer in hls_model.get_layers()}
    values = {}
    for line in output.splitlines():
        name, value = line.split()
        if name not in ('loss', 'out'):
            values.setdefault(name, []).append(float(value))
    return {
        layer.name: {
            'kernel': np.array(values[f'w{index[layer.name]}']).reshape(layer.get_weights()[0].shape),
            'bias': np.array(values[f'b{index[layer.name]}']),
        }
        for layer in model.layers
        if layer.get_weights()
    }


def test_an_io_stream_project_trains_bit_for_bit_like_io_parallel_and_like_keras(tmp_path):
    compiler()
    model = _chain()
    x, y = _samples(0, 4)
    steps = [(i, True) for i in range(4)]
    parallel = _project(tmp_path, 'io_parallel', model)
    stream = _project(tmp_path, 'io_stream', model)
    out_parallel = _run(tmp_path, *parallel, x, y, steps)
    out_stream = _run(tmp_path, *stream, x, y, steps)
    assert out_stream == out_parallel  # every loss, every output, every weight: the same text
    want = train(model, x, y, [[0, 1], [2, 3]], 2, {'name': 'SGD', 'learning_rate': LR}, 'mse')
    assert_close(_weights(out_stream, stream[0], model), want, weights_of(model), tier='wide')


def test_the_forward_pass_alone_matches_io_parallel_and_changes_nothing(tmp_path):
    compiler()
    model = _chain()
    x, y = _samples(1, 3)
    steps = [(i, False) for i in range(3)]
    out_parallel = _run(tmp_path, *_project(tmp_path, 'io_parallel', model), x, y, steps)
    stream = _project(tmp_path, 'io_stream', model)
    out_stream = _run(tmp_path, *stream, x, y, steps)
    assert out_stream == out_parallel
    start = weights_of(model)
    for name, tensors in _weights(out_stream, stream[0], model).items():
        for key, array in tensors.items():
            np.testing.assert_allclose(array, start[name][key], atol=1e-9)


def test_the_streams_the_backward_pass_needs_are_cloned_and_read_back_into_arrays(tmp_path):
    _, firmware = _project(tmp_path, 'io_stream', _chain())
    top = (firmware / 'training' / 'trainable_top.h').read_text()
    # the inputs of the second Dense layer and of the ReLU are the two intermediate tensors; the model input is the array x
    assert top.count('nnet::clone_stream<') == 2
    assert top.count('autograd::stream_to_array<') >= 3  # two saved tensors and the output
    for name in ('layer2_out', 'layer3_out'):
        assert 'hls::stream<' in top and f'{name}_save' in top and f'saved_{name}' in top
    # the consumers read the cloned stream, not the one the clone consumes
    assert 'nnet::relu<hid_result_t, layer3_t, relu_config3>(layer2_out_fwd, layer3_out' in top
    # a clone can only be dataflow-safe with a FIFO that holds the whole tensor until the backward pass reads it
    assert '#pragma HLS STREAM variable=layer2_out_save depth=1' in top


def test_the_stream_top_function_takes_arrays_of_scalars(tmp_path):
    _, firmware = _project(tmp_path, 'io_stream', _chain())
    top = (firmware / 'training' / 'trainable_top.h').read_text()
    assert 'inline void train_step(train_in_t' in top and 'train_out_t' in top
