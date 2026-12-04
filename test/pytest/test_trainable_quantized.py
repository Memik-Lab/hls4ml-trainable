"""Training of quantized layers: a hidden precise weight, and the quantized weight that the forward pass reads.

These tests were written before the mechanism (hidden weight bits, straight-through updates): those marked xfail fail
until their part of it exists; ``docs/trainable/QUANTIZED-TRAINING.md`` is the plan. They use hls4ml's own quantizer classes,
so they need neither QKeras nor HGQ2: ``test_trainable_quantized_qkeras.py`` and ``test_trainable_quantized_hgq2.py`` hold
the comparisons with the libraries' own training step.

The reference is the straight-through rule in exact arithmetic (every number here is a short binary fraction, which a double
holds exactly): per sample, the forward pass and the gradients read ``quantizer(hidden)``, and the update goes to ``hidden``.

Interface that the tests assume (see the plan): ``Model.HiddenBits`` is the number of extra low-order bits of the hidden
copy and ``Model.HiddenIntegerBits`` (default 2) the number of extra integer bits; the hidden copy of the weight array ``w2``
is the array ``w2_hidden``, it saturates, and ``w2_saturations`` counts the element updates that did.
"""

import subprocess

import numpy as np
import pytest
from trainable_quantized_utils import ArrayWeights, four_bits, train_and_dump
from trainable_utils import run_cpp, run_cpp_in_project, training_driver

import hls4ml
from hls4ml.converters.keras_v2_to_hls import parse_keras_model
from hls4ml.model import ModelGraph
from hls4ml.model.quantizers import BinaryQuantizer, TernaryQuantizer
from hls4ml.trainable import build
from hls4ml.trainable.config import ConfigError

LEARNING_RATE = 2**-6
HIDDEN_BITS = 16
N_IN, N_HID, N_OUT = 2, 2, 1


def binary_pair():
    return BinaryQuantizer(bits=2), BinaryQuantizer(bits=2)


# name -> (the quantizers of the weights and of the bias, the visible values of an array of hidden values as the reference
# computes them, the values of an array of stored weights: only the 1-bit kernel stores a code, 0 for -1)
QUANTIZERS = {
    'bits4': (lambda: (four_bits(), four_bits()), lambda h: np.clip(np.round(h * 8) / 8, -1.0, 0.875), lambda s: s),
    'binary': (binary_pair, lambda h: np.where(h >= 0, 1.0, -1.0), lambda s: s),
    # as hls4ml makes a QKeras binary(): 1 bit for the kernel, 2 bits for the bias
    'binary1bit': (
        lambda: (BinaryQuantizer(bits=1), BinaryQuantizer(bits=2)),
        lambda h: np.where(h >= 0, 1.0, -1.0),
        lambda s: 2.0 * s - 1.0,
    ),
    'ternary': (
        lambda: (TernaryQuantizer(), TernaryQuantizer()),
        lambda h: np.where(h > 0.5, 1.0, np.where(h <= -0.5, -1.0, 0.0)),
        lambda s: s,
    ),
}


def _model(
    tmp_path, latent, quantizers, hidden_bits=HIDDEN_BITS, model_extra=None, io_type='io_parallel', layers_extra=None
):
    """Two quantized Dense layers without activation, built by upstream's handlers; the weights in ``latent`` are the hidden
    values, and hls4ml stores ``quantizer(latent)``."""

    def dense(name, units):
        return {'class_name': 'Dense', 'config': {'name': name, 'units': units, 'use_bias': True, 'activation': 'linear'}}

    inputs = {'class_name': 'InputLayer', 'config': {'name': 'x', 'batch_input_shape': [None, N_IN], 'dtype': 'float32'}}
    layers = [inputs, dense('hid', N_HID), dense('out', N_OUT)]
    reader = ArrayWeights({key: value.copy() for key, value in latent.items()})
    parsed, input_layers, output_layers, _ = parse_keras_model(
        {'class_name': 'Sequential', 'config': {'layers': layers}}, reader
    )
    for layer in parsed:
        if layer['class_name'] == 'Dense':
            layer['weight_quantizer'], layer['bias_quantizer'] = quantizers()
    config = hls4ml.converters.create_config(backend='Vivado', io_type=io_type)
    config['OutputDir'] = str(tmp_path / 'prj')
    model_keys = {
        'Precision': 'fixed<32,12>',
        'ReuseFactor': 1,
        'Trainable': True,
        'Optimizer': {'name': 'SGD', 'learning_rate': LEARNING_RATE},
        'Losses': ['mse'],
        'BatchSize': 1,
        'HiddenBits': hidden_bits,
        **(model_extra or {}),
    }
    config['HLSConfig'] = {'Model': model_keys, 'LayerName': layers_extra or {}}
    return ModelGraph.from_layer_list(config, parsed, input_layers, output_layers)


def _reference(latent, visible, x, y, steps, limits=None, saturations=None):
    """The straight-through rule in doubles: the outputs of every step, and the hidden values at the end. With ``limits``
    (low, high) the hidden values saturate there, and ``saturations`` ({key: count}) counts the element updates that did."""
    hidden = {key: value.copy() for key, value in latent.items()}
    outputs = []

    def update(key, change):
        value = hidden[key] - LEARNING_RATE * change
        if limits is not None:
            saturations[key] = saturations.get(key, 0) + int(((value < limits[0]) | (value > limits[1])).sum())
            value = np.clip(value, *limits)
        hidden[key] = value

    for step in range(steps):
        sample, truth = x[step % len(x)], y[step % len(y)]
        w1, b1 = visible(hidden['hid', 'kernel']), visible(hidden['hid', 'bias'])
        w2, b2 = visible(hidden['out', 'kernel']), visible(hidden['out', 'bias'])
        h = sample @ w1 + b1
        prediction = h @ w2 + b2
        outputs.append(prediction)
        gradient = 2.0 * (prediction - truth)  # the loss is the sum of the squared errors
        back = w2 @ gradient
        update(('out', 'kernel'), np.outer(h, gradient))
        update(('out', 'bias'), gradient)
        update(('hid', 'kernel'), np.outer(sample, back))
        update(('hid', 'bias'), back)
    return np.array(outputs), hidden


def _train(tmp_path, hls_model, x, y, steps):
    """Write the project, run ``steps`` training steps, return (outputs per step, {array name: stored values at the end})."""
    hls_model.write()
    order = [(step % len(x), True) for step in range(steps)]
    source = training_driver(hls_model, x, y, order, batch_size=1)
    text = run_cpp_in_project(tmp_path / 'prj' / 'firmware', tmp_path, source)
    values = {}
    for line in text.splitlines():
        name, value = line.split()
        values.setdefault(name, []).append(float(value))
    return np.array(values.pop('out')).reshape(steps, N_OUT), {name: np.array(v) for name, v in values.items()}


def _stored(hls_model, dumps, key, shape):
    layer, which = key
    variable = hls_model.graph[layer].weights['weight' if which == 'kernel' else 'bias']
    return dumps[variable.name].reshape(shape)


def _values(decode, key, stored):
    return decode(stored) if key[1] == 'kernel' else stored


def _check(tmp_path, name, latent, x, y, steps):
    """Run the firmware and the reference and compare every output and every visible weight."""
    quantizers, visible, decode = QUANTIZERS[name]
    hls_model = _model(tmp_path, latent, quantizers)
    outputs, dumps = _train(tmp_path, hls_model, x, y, steps)
    expected_outputs, hidden = _reference(latent, visible, x, y, steps)
    np.testing.assert_array_equal(outputs, expected_outputs, err_msg='outputs per step')
    for key, value in hidden.items():
        stored = _values(decode, key, _stored(hls_model, dumps, key, value.shape))
        np.testing.assert_array_equal(stored, visible(value), err_msg=f'visible {key}')
    return expected_outputs, hidden


def _latent(values1, bias1, values2, bias2):
    return {
        ('hid', 'kernel'): np.array(values1, dtype=float).reshape(N_IN, N_HID),
        ('hid', 'bias'): np.array(bias1, dtype=float),
        ('out', 'kernel'): np.array(values2, dtype=float).reshape(N_HID, N_OUT),
        ('out', 'bias'): np.array(bias2, dtype=float),
    }


# On the grid of the 4-bit quantizer, so that the first forward pass is the same whatever the stored copy is.
ON_GRID = _latent([0.5, 0.25, -0.375, 0.625], [0.125, -0.25], [0.5, -0.5], [0.25])
OFF_GRID = _latent([0.34375, -0.15625, 0.78125, -0.71875], [0.09375, -0.34375], [0.65625, -0.59375], [0.21875])
X = np.array([[1.0, 0.5], [-0.5, 1.0], [0.5, -1.0], [1.0, 1.0]])
Y = np.array([[0.5], [-0.25], [0.75], [-0.5]])


def test_an_update_smaller_than_the_weight_step_is_not_lost(tmp_path):
    """The learning rate is 2^-6 and the weight step 2^-3: no single update moves a visible weight, their sum does."""
    _, hidden = _check(tmp_path, 'bits4', ON_GRID, X, Y, steps=32)
    quantize = QUANTIZERS['bits4'][1]
    assert any((quantize(value) != quantize(ON_GRID[key])).any() for key, value in hidden.items())  # something did move


def test_an_update_does_not_wrap_at_the_end_of_the_range(tmp_path):
    """Weights at the largest value of the format, pushed up by updates larger than its step: they stay there."""
    latent = _latent([0.875, 0.875, 0.875, 0.875], [0.0, 0.0], [0.875, 0.875], [0.0])
    x, y = np.array([[1.0, 1.0]]), np.array([[32.0]])
    _check(tmp_path, 'bits4', latent, x, y, steps=1)


@pytest.mark.parametrize(
    'name',
    [
        'bits4',
        'binary',
        'binary1bit',
        'ternary',
    ],
)
def test_training_follows_the_straight_through_rule(tmp_path, name):
    """Outputs of every step and visible weights at the end, bit for bit, for hidden values off every grid."""
    _check(tmp_path, name, OFF_GRID, X, Y, steps=48)


@pytest.mark.parametrize(
    'name',
    [
        'bits4',
        'binary',
        'binary1bit',
        'ternary',
    ],
)
def test_the_visible_weight_is_the_quantizer_of_the_hidden_weight(tmp_path, name):
    """After training, every stored weight is the quantizer applied to its hidden copy, which holds the reference's value."""
    quantizers, visible, decode = QUANTIZERS[name]
    hls_model = _model(tmp_path, OFF_GRID, quantizers)
    hls_model.write()
    declared = (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_weights.h').read_text()
    names = {key: hls_model.graph[key[0]].weights['weight' if key[1] == 'kernel' else 'bias'].name for key in OFF_GRID}
    missing = [f'{name}_hidden' for name in names.values() if f'{name}_hidden' not in declared]
    assert not missing, f'the generated code has no hidden copy: {missing}'

    steps = 48
    order = [(step % len(X), True) for step in range(steps)]
    source = training_driver(hls_model, X, Y, order, batch_size=1)
    prints = ''.join(
        f'for (int i = 0; i < {value.size}; i++) printf("{names[key]}_hidden %.17g\\n", (double){names[key]}_hidden[i]);\n'
        for key, value in OFF_GRID.items()
    )
    source = source[: source.rindex('}')] + prints + '}\n'
    dumps = {}
    for line in run_cpp_in_project(tmp_path / 'prj' / 'firmware', tmp_path, source).splitlines():
        array, value = line.split()
        dumps.setdefault(array, []).append(float(value))
    _, expected = _reference(OFF_GRID, visible, X, Y, steps)
    for key, value in expected.items():
        hidden = np.array(dumps[f'{names[key]}_hidden']).reshape(value.shape)
        np.testing.assert_array_equal(hidden, value, err_msg=f'hidden {key}')
        stored = np.array(dumps[names[key]]).reshape(value.shape)
        np.testing.assert_array_equal(_values(decode, key, stored), visible(hidden), err_msg=f'visible {key}')


@pytest.mark.parametrize('name', list(QUANTIZERS))
def test_the_first_forward_pass_reads_the_quantized_weights(tmp_path, name):
    """The reference's forward pass is the firmware's for every quantizer, so a failure above is a failure of training."""
    quantizers, visible, _ = QUANTIZERS[name]
    hls_model = _model(tmp_path, OFF_GRID, quantizers)
    hls_model.write()
    source = training_driver(hls_model, X, Y, [(index, False) for index in range(len(X))], batch_size=1)
    text = run_cpp_in_project(tmp_path / 'prj' / 'firmware', tmp_path, source)
    outputs = [float(line.split()[1]) for line in text.splitlines() if line.startswith('out ')]
    layers = ('hid', 'out')
    w1, w2 = (visible(OFF_GRID[layer, 'kernel']) for layer in layers)
    b1, b2 = (visible(OFF_GRID[layer, 'bias']) for layer in layers)
    np.testing.assert_array_equal(outputs, ((X @ w1 + b1) @ w2 + b2).ravel())


@pytest.mark.parametrize('integer_bits', [None, 0], ids=['two-more-by-default', 'none-more'])
def test_a_hidden_weight_saturates_above_the_visible_format_and_is_counted(tmp_path, integer_bits):
    """The visible format is ``fixed<4,1>``; the hidden copy holds ``integer_bits`` more integer bits and saturates there.
    A target far above pushes the weights past it, a target far below brings them back from the saturated value."""
    extra = {} if integer_bits is None else {'HiddenIntegerBits': integer_bits}
    bound = 2.0 ** (2 if integer_bits is None else integer_bits)
    limits = (-bound, bound - 2.0 ** -(3 + HIDDEN_BITS))
    x, y = np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([[256.0], [-8.0]])
    hls_model = _model(tmp_path, ON_GRID, lambda: (four_bits(), four_bits()), model_extra=extra)
    names = {key: hls_model.graph[key[0]].weights['weight' if key[1] == 'kernel' else 'bias'].name for key in ON_GRID}
    outputs, dumps = train_and_dump(
        tmp_path, hls_model, x, y, [(0, True), (1, True)], 1, hidden=list(names.values()), counted=list(names.values())
    )
    saturations = {}
    expected_outputs, hidden = _reference(ON_GRID, QUANTIZERS['bits4'][1], x, y, 2, limits, saturations)
    assert sum(saturations.values()) > 0  # the data do drive the weights past the range
    np.testing.assert_array_equal(outputs, expected_outputs, err_msg='outputs per step')
    for key, value in hidden.items():
        np.testing.assert_array_equal(dumps[f'{names[key]}_hidden'].reshape(value.shape), value, err_msg=f'hidden {key}')
        assert dumps[f'{names[key]}_saturations'][0] == saturations[key], key


@pytest.mark.parametrize(
    'io_type, strategy', [('io_stream', 'latency'), ('io_parallel', 'resource'), ('io_stream', 'resource')]
)
def test_the_hidden_copy_in_streams_and_in_the_resource_strategy(tmp_path, io_type, strategy):
    """The stream kernels update through the same call, and the Resource strategy keeps a kernel transposed: the hidden
    copy is in the same order. The layers are not square, so a wrong order cannot go unseen."""
    latent = _latent([0.34375, -0.15625, 0.78125, -0.71875], [0.09375, -0.34375], [0.65625, -0.59375], [0.21875])
    hls_model = _model(
        tmp_path, latent, lambda: (four_bits(), four_bits()), io_type=io_type, model_extra={'Strategy': strategy}
    )
    names = {key: hls_model.graph[key[0]].weights['weight' if key[1] == 'kernel' else 'bias'].name for key in latent}
    outputs, dumps = train_and_dump(
        tmp_path, hls_model, X, Y, [(step % len(X), True) for step in range(48)], 1, hidden=list(names.values())
    )
    expected_outputs, hidden = _reference(latent, QUANTIZERS['bits4'][1], X, Y, 48)
    np.testing.assert_array_equal(outputs, expected_outputs, err_msg='outputs per step')
    for (layer, which), value in hidden.items():
        got = dumps[f'{names[layer, which]}_hidden']
        transposed = which == 'kernel' and strategy == 'resource'
        np.testing.assert_array_equal(got, (value.T if transposed else value).reshape(-1), err_msg=f'hidden {layer} {which}')


def test_hidden_bits_can_be_set_for_one_layer(tmp_path):
    """``LayerName.<layer>.HiddenBits`` and ``HiddenIntegerBits`` override the model's: the types say so."""
    hls_model = _model(
        tmp_path,
        ON_GRID,
        lambda: (four_bits(), four_bits()),
        layers_extra={'out': {'HiddenBits': 5, 'HiddenIntegerBits': 0}},
    )
    hls_model.write()
    declared = (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_weights.h').read_text()
    hid, out = (hls_model.graph[name].weights['weight'].name for name in ('hid', 'out'))
    # one integer bit more than the format, so that leaving it is seen: 1 + 2 + 1 and 3 + 16 bits; 1 + 0 + 1 and 3 + 5
    assert f'typedef ap_fixed<23,4,AP_RND_CONV,AP_SAT> {hid}_hidden_t;' in declared
    assert f'typedef ap_fixed<10,2,AP_RND_CONV,AP_SAT> {out}_hidden_t;' in declared


@pytest.mark.parametrize('key', ['HiddenBits', 'HiddenIntegerBits'])
@pytest.mark.parametrize('value', [-1, 1.5, True])
def test_a_hidden_width_that_is_no_count_of_bits_is_refused(tmp_path, key, value):
    with pytest.raises(ConfigError, match=key):
        _model(tmp_path, ON_GRID, lambda: (four_bits(), four_bits()), model_extra={key: value})


def test_the_test_bench_dumps_the_hidden_copies_and_resumes_from_them(tmp_path):
    """Two epochs in one run, or one in each of two runs, the second started from the first's dump: the same weights."""
    hls_model = _model(tmp_path, OFF_GRID, lambda: (four_bits(), four_bits()))
    hls_model.write()
    project = tmp_path / 'prj'
    for name, values in (('train_x', X), ('train_y', Y)):
        (project / 'tb_data').mkdir(exist_ok=True)
        np.savetxt(project / 'tb_data' / f'{name}.dat', values)
    exe = build.build(project)

    def run(out, **args):
        command = [str(exe), f'out={tmp_path / out}', 'shuffle=0', *[f'{key}={value}' for key, value in args.items()]]
        result = subprocess.run(command, cwd=project, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-2000:]
        return {path.name: path.read_text() for path in sorted((tmp_path / out / 'weights_final').iterdir())}

    both = run('both', epochs=2)
    run('first', epochs=1)
    second = run('second', epochs=1, weights=tmp_path / 'first' / 'weights_final')
    kernel = hls_model.graph['hid'].weights['weight'].name
    assert {f'{kernel}.txt', f'{kernel}_hidden.txt', f'{kernel}_saturations.txt'} <= set(both)
    for name in both:
        if not name.endswith('_saturations.txt'):  # counted from the start of a run
            assert second[name] == both[name], name


def test_the_reference_moves_the_visible_weights_of_every_quantizer():
    """The data above exercise the quantizers: each of them changes some visible weight during the reference run."""
    for name, (_, visible, _) in QUANTIZERS.items():
        _, hidden = _reference(OFF_GRID, visible, X, Y, 48)
        assert any((visible(value) != visible(OFF_GRID[key])).any() for key, value in hidden.items()), name


def test_the_backward_pass_reads_a_one_bit_weight_as_minus_one_or_one(tmp_path):
    """hls4ml stores a 1-bit weight as 0 for -1 and 1 for 1. A frozen layer of such weights between two trained ones: the
    gradient that reaches the first must be that of the weights -1 and 1, not 0 and 1."""

    def dense(name, units):
        return {'class_name': 'Dense', 'config': {'name': name, 'units': units, 'use_bias': True, 'activation': 'linear'}}

    inputs = {'class_name': 'InputLayer', 'config': {'name': 'x', 'batch_input_shape': [None, N_IN], 'dtype': 'float32'}}
    latent = {
        ('pre', 'kernel'): np.array([[0.5, -0.25], [0.125, 0.75]]),
        ('pre', 'bias'): np.array([0.0625, -0.125]),
        ('mid', 'kernel'): np.array([[0.3, -0.6], [-0.2, 0.9]]),  # signs: + - / - +
        ('mid', 'bias'): np.array([0.25, 0.5]),
        ('out', 'kernel'): np.array([[0.5], [-0.75]]),
        ('out', 'bias'): np.array([0.125]),
    }
    parsed, input_layers, output_layers, _ = parse_keras_model(
        {'class_name': 'Sequential', 'config': {'layers': [inputs, dense('pre', 2), dense('mid', 2), dense('out', 1)]}},
        ArrayWeights({key: value.copy() for key, value in latent.items()}),
    )
    next(layer for layer in parsed if layer['name'] == 'mid')['weight_quantizer'] = BinaryQuantizer(bits=1)
    config = hls4ml.converters.create_config(backend='Vivado', io_type='io_parallel')
    config['OutputDir'] = str(tmp_path / 'prj')
    model_keys = {
        'Precision': 'fixed<32,12>',
        'ReuseFactor': 1,
        'Trainable': True,
        'Optimizer': {'name': 'SGD', 'learning_rate': LEARNING_RATE},
        'Losses': ['mse'],
        'BatchSize': 1,
    }
    config['HLSConfig'] = {'Model': model_keys, 'LayerName': {'mid': {'Trainable': False}}}
    hls_model = ModelGraph.from_layer_list(config, parsed, input_layers, output_layers)
    assert hls_model.graph['mid'].weights['weight'].type.precision.width == 1  # the layer this test is about
    steps = 8
    outputs, dumps = train_and_dump(tmp_path, hls_model, X, Y, [(i % len(X), True) for i in range(steps)], 1)
    hidden = {key: value.copy() for key, value in latent.items()}
    sign = np.where(latent['mid', 'kernel'] >= 0, 1.0, -1.0)
    expected = []
    for step in range(steps):
        x, y = X[step % len(X)], Y[step % len(Y)]
        a = x @ hidden['pre', 'kernel'] + hidden['pre', 'bias']
        b = a @ sign + hidden['mid', 'bias']
        p = b @ hidden['out', 'kernel'] + hidden['out', 'bias']
        expected.append(p)
        g = 2.0 * (p - y)
        gb = hidden['out', 'kernel'] @ g
        ga = sign @ gb
        hidden['out', 'kernel'] -= LEARNING_RATE * np.outer(b, g)
        hidden['out', 'bias'] -= LEARNING_RATE * g
        hidden['pre', 'kernel'] -= LEARNING_RATE * np.outer(x, ga)
        hidden['pre', 'bias'] -= LEARNING_RATE * ga
    np.testing.assert_allclose(outputs.ravel(), np.array(expected).ravel(), atol=2e-5)
    pre = hls_model.graph['pre'].weights['weight'].name
    np.testing.assert_allclose(dumps[pre].reshape(2, 2), hidden['pre', 'kernel'], atol=2e-5)


def test_the_relu_backward_is_zero_above_the_largest_output_of_a_quantized_relu(tmp_path):
    """QKeras' ``quantized_relu(4, 0)`` clips to 0.9375: its gradient is 1 for x > 0 up to that value, 0 elsewhere."""
    source = """
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/relu_backprop.h"
struct plain { static const unsigned n_in = 7; typedef ap_fixed<24,8> grad_t; typedef ap_fixed<24,8> in_grad_t; };
struct clipped : plain { static constexpr double relu_upper = 0.9375; };
template <class C> void run() {
    ap_fixed<24,8> x[7] = {-1, 0, 0.0001, 0.5, 0.9375, 0.9376, 3}, g[7] = {1, 1, 1, 1, 1, 1, 1}, gx[7];
    nnet::relu_backpass<C>(g, gx, x);
    for (int i = 0; i < 7; i++) printf("%g ", (double)gx[i]);
    printf("\\n");
}
int main() { run<plain>(); run<clipped>(); }
"""
    plain, clipped = (line.split() for line in run_cpp(tmp_path, source).splitlines())
    assert plain == ['0', '0', '1', '1', '1', '1', '1']
    assert clipped == ['0', '0', '1', '1', '1', '0', '0']
