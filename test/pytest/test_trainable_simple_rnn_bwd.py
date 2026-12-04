"""SIMPLERNN-BWD-P: backward through time of a SimpleRNN layer and the update of its parameters (io_parallel), against Keras.

As for the GRU, the first test is the one that matters before anything is reused: the forward the backward recomputes from
the saved input is, bit for bit, what upstream's ``simple_rnn_stack`` computes (the state after every step, for each
activation hls4ml's cell offers). Then Keras is the oracle for networks with a SimpleRNN (the last state, or every step),
with and without a layer in front that the gradient must reach through it. The tanh and the sigmoid are tables: those
networks are compared at the table tier; relu and linear are exact. Keras' SimpleRNN has no recurrent bias: hls4ml's zeros
stay at zero.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler, convert, run_cpp_in_project

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

STEPS, FEATURES, UNITS = 6, 4, 5
ACTIVATIONS = ['tanh', 'sigmoid', 'relu', 'linear']
TABLE_ACTIVATIONS = ('tanh', 'sigmoid')


def _model(activation='tanh', return_sequences=False, front=True, steps=STEPS, features=FEATURES, units=UNITS):
    inp = keras.Input((steps, features), name='x')
    h = keras.layers.Dense(features, name='front')(inp) if front else inp
    h = keras.layers.SimpleRNN(units, activation=activation, return_sequences=return_sequences, name='rnn')(h)
    if return_sequences:
        h = keras.layers.Flatten(name='flat')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _tables(config):
    # the activation of the tanh and the sigmoid is a table: a large one, with values held in a wide type
    config['LayerName']['rnn']['TableSize'] = 16384
    config['LayerName']['rnn']['Precision']['table'] = 'fixed<40,8,RND,SAT>'


def _scale_weights(model, seed=7, scale=0.9):
    rnn = model.get_layer('rnn')
    rng = np.random.default_rng(seed)
    rnn.set_weights([rng.uniform(-scale, scale, w.shape) for w in rnn.get_weights()])


def _write(tmp_path, model, edit=None):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    if edit:
        edit(config)
    graph = convert(model, config, tmp_path / 'prj')
    graph.write()
    return graph


@pytest.mark.parametrize('activation', ACTIVATIONS)
def test_the_recorded_forward_is_upsteams_forward_bit_for_bit(tmp_path, activation):
    compiler()
    model = _model(activation, return_sequences=True, front=False)
    _scale_weights(model, scale=0.5)
    graph = _write(tmp_path, model, _tables)
    layer = next(layer for layer in graph.get_layers() if layer.name == 'rnn')
    config = f'config{layer.index}'
    in_t, out_t = layer.get_input_variable().type.name, layer.get_output_variable().type.name
    names = {key: layer.get_weights(key).name for key in ('weight', 'recurrent_weight', 'bias', 'recurrent_bias')}
    loads = ''.join(
        f'    nnet::load_weights_from_txt<{w.type.name}, {w.data_length}>({w.name}, "{w.name}.txt");\n'
        for w in (layer.get_weights(key) for key in names)
    )
    args = ', '.join(names[key] for key in ('weight', 'recurrent_weight', 'bias', 'recurrent_bias'))
    values = ', '.join(
        repr(float(v)) for v in np.round(np.random.default_rng(3).uniform(-1, 1, STEPS * FEATURES) * 256) / 256
    )
    source = f"""
#include <cstdio>
#include "defines.h"
#include "parameters.h"
#include "autograd/simple_rnn_backprop.h"
struct tc : {config} {{ typedef {out_t} state_t; }};
int main() {{
    double x_in[{STEPS * FEATURES}] = {{{values}}};
    {in_t} x[{STEPS * FEATURES}];
    for (int i = 0; i < {STEPS * FEATURES}; i++) x[i] = x_in[i];
    {out_t} y[{STEPS * UNITS}];
{loads}    nnet::simple_rnn_stack<{in_t}, {out_t}, {config}>(x, y, {args});
    tc::accum_t sums[{STEPS * UNITS}];
    tc::state_t h[({STEPS} + 1) * {UNITS}];
    nnet::simple_rnn_forward_record<tc>(x, {args}, sums, h);
    int different = 0;
    for (int t = 0; t < {STEPS}; t++)
        for (int u = 0; u < {UNITS}; u++)
            different += !(y[t * {UNITS} + u] == h[(t + 1) * {UNITS} + u]);
    printf("%d %.17g %.17g\\n", different, (double)y[{STEPS * UNITS - 1}], (double)h[{(STEPS + 1) * UNITS - 1}]);
}}
"""
    different, forward, recorded = run_cpp_in_project(tmp_path / 'prj' / 'firmware', tmp_path, source).split()
    assert int(different) == 0 and forward == recorded and float(forward) != 0.0, (different, forward, recorded)


@pytest.mark.parametrize('activation', ACTIVATIONS)
def test_a_simple_rnn_layer_is_in_the_plan(tmp_path, activation):
    model = _model(activation)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'),
        ('rnn', 'simple_rnn'),
        ('front', 'conv1d'),
    ]


def _train(tmp_path, model, activation='tanh', io_type='io_parallel', optimizer=None, epochs=4):
    compiler()
    keras.utils.set_random_seed(0)
    _scale_weights(model, scale=0.25 if activation == 'linear' else 0.9)  # a linear cell with larger weights diverges
    rng = np.random.default_rng(1)
    steps, features = model.input_shape[1:]
    x = np.round(rng.uniform(-1, 1, (8, steps * features)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (steps * features, 2)) * 0.2))
    bench = Bench(
        tmp_path,
        model,
        x,
        y,
        optimizer or {'name': 'SGD', 'learning_rate': 2**-4},
        batch_size=4,
        edit=_tables,
        io_type=io_type,
    )
    tier = 'table' if activation in TABLE_ACTIVATIONS else 'wide'
    result = bench.check('simple_rnn', tier=tier, epochs=epochs, seed=1)
    assert result['passed'], {name: item for name, item in result['tensors'].items() if item['ratio'] > TIERS[tier]}
    return result


@pytest.mark.parametrize('activation', ACTIVATIONS)
@pytest.mark.parametrize('return_sequences', [False, True], ids=['last_state', 'sequences'])
def test_a_network_with_a_simple_rnn_trains_like_keras(tmp_path, activation, return_sequences):
    result = _train(tmp_path, _model(activation, return_sequences=return_sequences), activation)
    tensors = result['tensors']
    assert {'rnn/kernel', 'rnn/recurrent_kernel', 'rnn/bias', 'out/kernel'} <= set(tensors)
    assert tensors['rnn/kernel']['update'] > 1e-4 and tensors['rnn/recurrent_kernel']['update'] > 1e-4
    assert tensors['front/kernel']['update'] > 1e-4  # the gradient crossed the SimpleRNN


def test_a_simple_rnn_on_the_model_input_trains_like_keras(tmp_path):
    result = _train(tmp_path, _model(front=False))
    assert result['tensors']['rnn/kernel']['update'] > 1e-4


def test_the_resource_strategy_is_refused_before_a_file_is_written(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    config['Model']['Strategy'] = 'Resource'
    graph = convert(model, config, tmp_path / 'prj')
    with pytest.raises(BackwardSupportError, match='latency strategy'):
        graph.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()
