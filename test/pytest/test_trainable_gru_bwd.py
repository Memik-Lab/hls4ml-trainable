"""GRU-BWD-P: backward through time of a GRU layer and the update of its parameters (io_parallel), against Keras.

upstream rewrote nnet_recurrent.h after the first GRU kernel was written (reset_after=False, a new Resource cell, a
new stack), so the first test is the one that matters before anything is reused: the forward the backward recomputes from
the saved input is, bit for bit, what upstream's ``gru_stack`` computes (the hidden state after every step, both
reset_after settings). Then the gradient of one sample against Keras, and Keras as the oracle for networks with a GRU (the
last state, or every step), with and without a layer in front that the gradient must reach through the GRU, trained with
SGD at the table tier (the activations are tables). Adam is not used on these networks: it turns the sign of a near-zero
gradient into a full step, so it differs from Keras on such elements by the noise of the two sides (as noted for M4).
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


def _model(reset_after=True, return_sequences=False, steps=STEPS, features=FEATURES, units=UNITS, front=True):
    inp = keras.Input((steps, features), name='x')
    h = keras.layers.Dense(features, name='front')(inp) if front else inp
    h = keras.layers.GRU(units, reset_after=reset_after, return_sequences=return_sequences, name='rnn')(h)
    if return_sequences:
        h = keras.layers.Flatten(name='flat')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _tables(config):
    # the activations are tables: a large one, with values held in a wide type (the default is 10 fractional bits)
    config['LayerName']['rnn']['TableSize'] = 16384
    config['LayerName']['rnn']['Precision']['table'] = 'fixed<40,8,RND,SAT>'


def _scale_weights(model, seed=7):
    rnn = model.get_layer('rnn')
    rng = np.random.default_rng(seed)
    rnn.set_weights([rng.uniform(-0.9, 0.9, w.shape) for w in rnn.get_weights()])


def _write(tmp_path, model, edit=None):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    if edit:
        edit(config)
    graph = convert(model, config, tmp_path / 'prj')
    graph.write()
    return graph


@pytest.mark.parametrize('reset_after', [True, False], ids=['reset_after', 'reset_before'])
def test_the_recorded_forward_is_upsteams_forward_bit_for_bit(tmp_path, reset_after):
    compiler()
    model = _model(reset_after=reset_after, return_sequences=True, front=False)
    _scale_weights(model)
    graph = _write(tmp_path, model, _tables)
    layer = next(layer for layer in graph.get_layers() if layer.name == 'rnn')
    n, config = layer.index, f'config{layer.index}'
    in_t, out_t = layer.get_input_variable().type.name, layer.get_output_variable().type.name
    names = {key: layer.get_weights(key).name for key in ('weight', 'recurrent_weight', 'bias', 'recurrent_bias')}
    # the weights of a project are text files that its firmware loads at run time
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
#include "autograd/gru_backprop.h"
struct tc : {config} {{ typedef {out_t} state_t; }};
int main() {{
    double x_in[{STEPS * FEATURES}] = {{{values}}};
    {in_t} x[{STEPS * FEATURES}];
    for (int i = 0; i < {STEPS * FEATURES}; i++) x[i] = x_in[i];
    {out_t} y[{STEPS * UNITS}];
{loads}    nnet::gru_stack<{in_t}, {out_t}, {config}>(x, y, {args});
    tc::accum_t z[{STEPS * UNITS}], r[{STEPS * UNITS}], hh[{STEPS * UNITS}], p[{STEPS * UNITS}];
    tc::state_t m[{STEPS * UNITS}], h[{STEPS + 1}*{UNITS}];
    nnet::gru_forward_record<tc>(x, {args}, z, r, hh, p, m, h);
    int different = 0;
    for (int t = 0; t < {STEPS}; t++)
        for (int u = 0; u < {UNITS}; u++)
            different += !(y[t * {UNITS} + u] == h[(t + 1) * {UNITS} + u]);
    printf("%d %.17g %.17g\\n", different, (double)y[{STEPS * UNITS - 1}], (double)h[{(STEPS + 1) * UNITS - 1}]);
}}
"""
    different, forward, recorded = run_cpp_in_project(tmp_path / 'prj' / 'firmware', tmp_path, source).split()
    assert int(different) == 0 and forward == recorded and float(forward) != 0.0, (different, forward, recorded)
    assert n >= 0


def test_a_gru_layer_is_in_the_plan(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [('out', 'dense'), ('rnn', 'gru'), ('front', 'conv1d')]


def _train(tmp_path, model, io_type='io_parallel', optimizer=None, epochs=4):
    compiler()
    keras.utils.set_random_seed(0)
    _scale_weights(model)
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
    result = bench.check('gru', tier='table', epochs=epochs, seed=1)
    assert result['passed'], {name: item for name, item in result['tensors'].items() if item['ratio'] > TIERS['table']}
    return result


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(),
        dict(return_sequences=True),
        dict(reset_after=False),
        dict(reset_after=False, return_sequences=True),
        dict(front=False),
    ],
    ids=['last_state', 'sequences', 'reset_before', 'reset_before_sequences', 'no_layer_in_front'],
)
def test_a_network_with_a_gru_trains_like_keras(tmp_path, kwargs):
    result = _train(tmp_path, _model(**kwargs))
    tensors = result['tensors']
    assert {'rnn/kernel', 'rnn/recurrent_kernel', 'rnn/bias', 'out/kernel'} <= set(tensors)
    assert tensors['rnn/kernel']['update'] > 1e-4 and tensors['rnn/recurrent_kernel']['update'] > 1e-4
    if 'front' in tensors or kwargs.get('front', True):
        assert tensors['front/kernel']['update'] > 1e-4  # the gradient crossed the GRU


def test_the_resource_strategy_is_refused_before_a_file_is_written(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    config['Model']['Strategy'] = 'Resource'
    graph = convert(model, config, tmp_path / 'prj')
    with pytest.raises(BackwardSupportError, match='latency strategy'):
        graph.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()


def test_other_activations_are_refused_with_a_message(tmp_path):
    inp = keras.Input((STEPS, FEATURES), name='x')
    h = keras.layers.GRU(UNITS, activation='relu', name='rnn')(keras.layers.Dense(FEATURES, name='front')(inp))
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(h))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    with pytest.raises(BackwardSupportError, match='tanh and sigmoid'):
        convert(model, config, tmp_path / 'prj').write()


def _keras_gradient(model, x, g):
    """Keras' gradient of sum(g * output of the GRU) for one sample: (d input of the GRU, d kernel, d recurrent, d bias)."""
    import tensorflow as tf

    rnn = model.get_layer('rnn')
    probe = keras.Model(model.input, rnn.output) if not isinstance(rnn.input, list) else None
    inp = tf.constant(x.reshape(1, *model.input_shape[1:]), dtype='float32')
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(inp)
        out = probe(inp)
        loss = tf.reduce_sum(tf.constant(g.reshape(out.shape), dtype=out.dtype) * out)
    grads = tape.gradient(loss, [inp, *rnn.weights])
    return [np.asarray(v) for v in grads]


@pytest.mark.parametrize('reset_after', [True, False], ids=['reset_after', 'reset_before'])
@pytest.mark.parametrize('return_sequences', [False, True], ids=['last_state', 'sequences'])
def test_the_gradient_of_one_sample_is_keras(tmp_path, reset_after, return_sequences):
    compiler()
    model = _model(reset_after=reset_after, return_sequences=return_sequences, front=False)
    _scale_weights(model)
    rnn = model.get_layer('rnn')
    # the output of the GRU as the model sees it, so the probe model used by the oracle has the GRU as its last layer
    probe_model = keras.Model(model.input, rnn.output)
    graph = _write(tmp_path, model, _tables)
    layer = next(layer for layer in graph.get_layers() if layer.name == 'rnn')
    config, in_t, out_t = f'config{layer.index}', layer.get_input_variable().type.name, layer.get_output_variable().type.name
    names = {key: layer.get_weights(key) for key in ('weight', 'recurrent_weight', 'bias', 'recurrent_bias')}
    rng = np.random.default_rng(11)
    x = np.round(rng.uniform(-1, 1, STEPS * FEATURES) * 256) / 256
    n_out = (STEPS if return_sequences else 1) * UNITS
    g = rng.uniform(-1, 1, n_out)
    values = lambda a: ', '.join(repr(float(v)) for v in a)  # noqa: E731
    args = ', '.join(w.name for w in names.values())
    loads = ''.join(
        f'    nnet::load_weights_from_txt<{w.type.name}, {w.data_length}>({w.name}, "{w.name}.txt");\n'
        for w in names.values()
    )
    copies = ''.join(
        f'    {w.type.name} old_{key}[{w.data_length}];\n'
        f'    for (int i = 0; i < {w.data_length}; i++) old_{key}[i] = {w.name}[i];\n'
        for key, w in names.items()
    )
    prints = ''.join(
        f'    for (int i = 0; i < {w.data_length}; i++) printf("%.17g ", (double)(old_{key}[i] - {w.name}[i]));\n'
        '    printf("\\n");\n'
        for key, w in names.items()
    )
    source = f"""
#include <cstdio>
#include "defines.h"
#include "parameters.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/gru_backprop.h"
typedef ap_fixed<40, 10> opt_scalar_t;
typedef ap_fixed<48, 16, AP_RND, AP_SAT> wide_t;
struct tc : {config} {{
    typedef {out_t} state_t;
    static const bool trained = true;
    static const bool needs_input_grad = true;
    static const unsigned batch_log2 = 0;
    typedef wide_t grad_t; typedef wide_t in_grad_t; typedef wide_t grad_accum_t;
    typedef wide_t opt_m_t; typedef wide_t opt_v_t;
    typedef autograd::Sgd rule_t;
    static const int n_weights = 0; static const int n_bias = 0; static const int n_rows = 0;
}};
int main() {{
{loads}{copies}    double x_in[{STEPS * FEATURES}] = {{{values(x)}}};
    double g_in[{n_out}] = {{{values(g)}}};
    {in_t} x[{STEPS * FEATURES}];
    tc::grad_t gy[{n_out}];
    tc::in_grad_t gx[{STEPS * FEATURES}];
    for (int i = 0; i < {STEPS * FEATURES}; i++) x[i] = x_in[i];
    for (int i = 0; i < {n_out}; i++) gy[i] = g_in[i];
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = 1.0; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
    nnet::gru_backpass<tc>(gy, gx, x, {args}, true, hyper);
    for (int i = 0; i < {STEPS * FEATURES}; i++) printf("%.17g ", (double)gx[i]); printf("\\n");
{prints}}}
"""
    lines = [
        np.array(line.split(), dtype=float)
        for line in run_cpp_in_project(tmp_path / 'prj' / 'firmware', tmp_path, source).splitlines()
    ]
    dx, dw, du, db, dbr = lines
    keras_dx, keras_dw, keras_du, keras_db = _keras_gradient(probe_model, x, g)
    np.testing.assert_allclose(dx, keras_dx.ravel(), rtol=5e-3, atol=3e-3)
    np.testing.assert_allclose(dw, keras_dw.ravel(), rtol=5e-3, atol=3e-3)
    np.testing.assert_allclose(du, keras_du.ravel(), rtol=5e-3, atol=3e-3)
    if reset_after:
        np.testing.assert_allclose(np.concatenate([db, dbr]), keras_db.ravel(), rtol=5e-3, atol=3e-3)
    else:
        np.testing.assert_allclose(db, keras_db.ravel(), rtol=5e-3, atol=3e-3)
        assert not dbr.any()  # the recurrent bias Keras has not is not trained
