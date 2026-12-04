"""The clock of the training step. Every module of the step meets the clock, but the generated ``train_step``
calls the layers one after the other and the tool chains the end of a dense layer, a ReLU and the start of the next
layer in one state (7.8 ns for the jets network, 5.9 ns for the CNN, against a 3.6 ns clock of the inference project).
``Model.ForwardStyle`` (io_parallel) says how the forward chain is written:

* ``registered`` (the default): every call of a light layer (activation, pooling, softmax, add, normalization) goes through a
  function of its own with a latency of at least one cycle, so its output is registered;
* ``pipelined``: the whole forward chain is one pipelined function, as upstream writes ``myproject()``;
* ``chained``: the calls in ``train_step`` one after the other, as before (the tool chains the layers in one state).

The host compiler ignores pragmas, so what is checked here is that the change is only functions and pragmas: the layer calls
are the same, and a trained network gives the same weights bit for bit. The clock itself is measured by csynth (the synthesis
baseline, ``docs/trainable/synthesis``).
"""

import re
from collections import Counter

import keras
import numpy as np
import pytest
from trainable_quantized_utils import train_and_dump
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.config import ConfigError, parse_training_config

STYLES = ('registered', 'pipelined', 'chained')
# the lines that a style adds to the header of 'chained': functions, their calls, pragmas, a comment, aliases defined again
ADDED = (
    'inline void train_forward(',
    'inline void train_register_',
    'train_forward(',
    'train_register_',
    '#pragma HLS',
    '//',
    'auto& ',
    'nnet::',  # the call inside a function of its own (checked to be the same call below)
)


def mlp():
    inp = keras.Input((4,), name='x')
    h = keras.layers.Dense(5, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def cnn():
    """A pooling and a Flatten after a convolution: the output of the Flatten is an alias of the array before it."""
    inp = keras.Input((6, 6, 1), name='x')
    h = keras.layers.Conv2D(2, 3, activation='relu', name='conv')(inp)
    h = keras.layers.MaxPooling2D(2, name='pool')(h)
    h = keras.layers.Flatten(name='flat')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def project(tmp_path, model, name, style):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    config['Model'].update({'Precision': 'fixed<24,8,RND,SAT>', 'ReuseFactor': 1, 'ForwardStyle': style})
    return convert(model, config, tmp_path / name)


def top_text(tmp_path, model, style):
    project(tmp_path, model, style, style).write()
    return (tmp_path / style / 'firmware' / 'training' / 'trainable_top.h').read_text()


def calls(text):
    """The layer calls of a header, as written (the comment after one is left out)."""
    return Counter(re.sub(r'\s+', ' ', m.group(0)).strip() for m in re.finditer(r'nnet::\w+<[^;]*;', text))


def test_the_key_is_read_and_defaults_to_registered():
    section = {'Trainable': True, 'Optimizer': 'SGD', 'Losses': ['mse'], 'BatchSize': 2}
    assert parse_training_config({'Model': section}).forward_style == 'registered'
    for style in STYLES:
        assert parse_training_config({'Model': {**section, 'ForwardStyle': style}}).forward_style == style
    with pytest.raises(ConfigError, match='ForwardStyle'):
        parse_training_config({'Model': {**section, 'ForwardStyle': 'fast'}})


@pytest.mark.parametrize('make', [mlp, cnn], ids=['mlp', 'cnn'])
def test_the_light_layers_are_called_through_a_function_with_a_latency_of_a_cycle(tmp_path, make):
    text = top_text(tmp_path, make(), 'registered')
    wrappers = re.findall(r'inline void (train_register_\d+)\([^)]*\) \{(.*?)\n\}', text, re.S)
    assert wrappers
    for _, body in wrappers:
        assert '#pragma HLS INLINE off' in body and '#pragma HLS LATENCY min=1' in body
        assert body.count('nnet::') == 1
        assert not re.search(r'nnet::(dense|conv)', body)  # the heavy layers register their results themselves
    step = text[text.index('inline void train_step(') :]
    assert 'nnet::relu<' not in step and 'nnet::dense<' in step  # the activations moved, the dense layers did not
    assert 'train_forward' not in text


@pytest.mark.parametrize('make', [mlp, cnn], ids=['mlp', 'cnn'])
def test_the_forward_chain_is_a_pipelined_function_that_train_step_calls(tmp_path, make):
    text = top_text(tmp_path, make(), 'pipelined')
    function = text[text.index('inline void train_forward(') : text.index('inline void train_step(')]
    assert '#pragma HLS PIPELINE' in function and 'nnet::' in function
    step = text[text.index('inline void train_step(') :]
    assert 'train_forward(' in step and 'nnet::' not in step.split('losses::')[0]
    assert 'train_register' not in text


@pytest.mark.parametrize('style', ['registered', 'pipelined'])
@pytest.mark.parametrize('make', [mlp, cnn], ids=['mlp', 'cnn'])
def test_a_style_differs_from_chained_only_by_functions_and_pragmas_and_the_layer_calls_are_the_same(tmp_path, make, style):
    model = make()
    on = top_text(tmp_path, model, style)
    off = top_text(tmp_path, model, 'chained')
    on_lines = Counter(line.strip() for line in on.splitlines())
    off_lines = Counter(line.strip() for line in off.splitlines())
    gone = [line for line in off_lines - on_lines if not line.startswith(('nnet::', 'train_register_'))]
    assert not gone, gone  # nothing of the old header is lost but the lines of the calls that moved
    odd = [line for line in on_lines - off_lines if line and line != '}' and not line.startswith(ADDED)]
    assert not odd, odd
    assert calls(on) == calls(off)  # the same layer calls with the same arguments


def test_chained_calls_the_layers_in_train_step(tmp_path):
    text = top_text(tmp_path, mlp(), 'chained')
    assert 'train_forward' not in text and 'train_register' not in text and 'nnet::relu<' in text


def test_the_arrays_the_backward_pass_reads_are_the_ones_the_forward_pass_wrote(tmp_path):
    text = top_text(tmp_path, cnn(), 'pipelined')
    function = text[text.index('inline void train_forward(') : text.index('inline void train_step(')]
    assert 'auto& ' in text and 'auto& ' in function  # the alias of the Flatten, where each side needs it


@pytest.mark.parametrize('style', ['registered', 'pipelined'])
@pytest.mark.parametrize('make', [mlp, cnn], ids=['mlp', 'cnn'])
def test_a_trained_network_has_the_same_weights_bit_for_bit(tmp_path, make, style):
    compiler()
    model = make()
    rng = np.random.default_rng(2)
    for layer in model.layers:
        if layer.get_weights():
            layer.set_weights([rng.uniform(-0.8, 0.8, w.shape) for w in layer.get_weights()])
    size = int(np.prod(model.input_shape[1:]))
    x = np.round(rng.uniform(-1, 1, (8, size)) * 256) / 256
    y = np.round(rng.uniform(-1, 1, (8, 2)) * 256) / 256
    order = [(i, True) for i in range(8)]
    results = []
    for name in (style, 'chained'):
        (tmp_path / name).mkdir()
        outputs, weights = train_and_dump(tmp_path / name, project(tmp_path / name, model, 'prj', name), x, y, order, 2)
        results.append((outputs, weights))
    assert np.array_equal(results[0][0], results[1][0])
    assert results[0][1].keys() == results[1][1].keys()
    for key in results[0][1]:
        assert np.array_equal(results[0][1][key], results[1][1][key]), key
