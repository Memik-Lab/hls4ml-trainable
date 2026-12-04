"""GELU-BWD and SWISH-BWD (io_parallel): forward and backward of the two activations, against Keras.

hls4ml has no forward kernel for either (its converter makes Activation layers named 'gelu' and 'silu' and the generated call
does not exist), so the forward kernels are ours too: tables like hls4ml's sigmoid, over [-8, 8) for GELU and [-16, 16) for
swish (nnet_utils/nnet_activation_extra.h), with the derivative read from a table over the same bins. GELU is the exact one
(erf); Keras' swish is hls4ml's 'silu'. The tolerance of a table is its resolution: the half bin times the largest slope
(forward) or curvature (derivative) of the function.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
TABLE_T = 'ap_fixed<32,8,AP_RND,AP_SAT>'

# name -> (Keras name, hls4ml name, range of the table, largest |f'|, largest |f''|)
FUNCTIONS = {
    'gelu': ('gelu', 'gelu', 8, 1.13, 0.80),
    'swish': ('swish', 'silu', 16, 1.10, 0.50),
}


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras(name, x, g=None):
    """The oracle: Keras' activation (float64) and, with an upstream gradient g, its gradient."""
    import tensorflow as tf

    layer = keras.layers.Activation(FUNCTIONS[name][0], dtype='float64')
    x_t = tf.constant(x)
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    if g is None:
        return y.numpy()
    return tape.gradient(y, x_t, output_gradients=tf.constant(g)).numpy()


def _grid(name):
    """Values across and beyond the table range, and the bin edges (where the bin of a value is decided)."""
    r = FUNCTIONS[name][2]
    rng = np.random.default_rng(1)
    inside = np.round(rng.uniform(-r, r, 120) * 1024) / 1024
    edges = np.array([-r, -r + 2**-9, -1.0, -(2**-10), 0.0, 2**-10, 1.0, r - 2**-9, r - 2**-10])
    beyond = np.array([r, r + 0.25, 2 * r, -r - 2**-10, -r - 0.25, -2 * r, 30.0])
    return np.concatenate([inside, edges, beyond])


def _forward_program(tmp_path, name, x, table_size, table_t=TABLE_T, io_t='ap_fixed<24,10>', res_t='ap_fixed<40,18>'):
    n = len(x)
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_activation_extra.h"
struct cfg {{
    static const unsigned n_in = {n};
    static const unsigned table_size = {table_size};
    typedef {table_t} table_t;
}};
int main() {{
    double x_in[{n}] = {{{_values(x)}}};
    {io_t} x[{n}];
    {res_t} y[{n}];
    for (int i = 0; i < {n}; i++) x[i] = x_in[i];
    nnet::{FUNCTIONS[name][1]}<{io_t}, {res_t}, cfg>(x, y);
    for (int i = 0; i < {n}; i++) printf("%.17g ", (double)y[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, src).split(), dtype=float)


def _backward_program(tmp_path, name, pre, g, table_size, table_t=TABLE_T, in_grad_t=WIDE):
    n = len(pre)
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/smooth_activation_backprop.h"
struct cfg {{
    static const unsigned n_in = {n};
    static const unsigned table_size = {table_size};
    typedef {table_t} table_t;
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
int main() {{
    double pre_in[{n}] = {{{_values(pre)}}};
    double g_in[{n}] = {{{_values(g)}}};
    ap_fixed<24, 10> pre[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; gy[i] = g_in[i]; }}
    nnet::{FUNCTIONS[name][1]}_backpass<cfg>(gy, gx, pre);
    for (int i = 0; i < {n}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, src).split(), dtype=float)


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('table_size', [16384, 1024])
def test_the_forward_table_is_within_its_resolution_of_keras(tmp_path, name, table_size):
    _, _, r, slope, _ = FUNCTIONS[name]
    x = _grid(name)
    got = _forward_program(tmp_path, name, x, table_size)
    step = 2 * r / table_size
    bound = 1.05 * slope * step / 2 + 1e-5
    inside = np.abs(x) < r
    np.testing.assert_allclose(got[inside], _keras(name, x)[inside], atol=bound)
    # beyond the table the function is x or 0 to within the tail of the function
    np.testing.assert_allclose(got[~inside], _keras(name, x)[~inside], atol=5e-5, rtol=1e-5)


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('table_size', [16384, 1024])
def test_the_derivative_table_is_within_its_resolution_of_keras(tmp_path, name, table_size):
    _, _, r, _, curvature = FUNCTIONS[name]
    pre = _grid(name)
    g = np.random.default_rng(2).uniform(-1, 1, len(pre))
    got = _backward_program(tmp_path, name, pre, g, table_size)
    step = 2 * r / table_size
    bound = 1.05 * curvature * step / 2 * np.abs(g) + 1e-5
    inside = np.abs(pre) < r
    assert (np.abs(got - _keras(name, pre, g))[inside] <= bound[inside]).all()
    np.testing.assert_allclose(got[~inside], _keras(name, pre, g)[~inside], atol=1e-5)


@pytest.mark.parametrize('name', FUNCTIONS)
def test_the_value_and_the_slope_of_an_element_come_from_the_same_bin(tmp_path, name):
    """Inside a bin the table is constant: two inputs of one bin give one forward value and one slope."""
    r = FUNCTIONS[name][2]
    table_size = 1024
    step = 2 * r / table_size
    base = np.array([-r + 10 * step, -r + 500 * step, 3 * step])  # bin edges: +0.1 and +0.9 step stay in the bin
    x = np.concatenate([base + 0.1 * step, base + 0.9 * step])
    got = _forward_program(tmp_path, name, x, table_size, io_t='ap_fixed<32,12>')
    slopes = _backward_program(tmp_path, name, x, np.ones(len(x)), table_size)
    half = len(base)
    assert (got[:half] == got[half:]).all() and (slopes[:half] == slopes[half:]).all()


def _model(name):
    inp = keras.Input((6,), name='x')
    h = keras.layers.Dense(5, name='hid')(inp)
    h = keras.layers.Activation(FUNCTIONS[name][0], name='act')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


@pytest.mark.parametrize('name', FUNCTIONS)
def test_the_activation_is_converted_and_is_in_the_plan(tmp_path, name):
    model = _model(name)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    assert [(layer.name, layer.get_attr('activation')) for layer in hls_model.get_layers() if layer.name == 'act'] == [
        ('act', FUNCTIONS[name][1])
    ]
    plan = plan_backward(hls_model)
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'),
        ('act', FUNCTIONS[name][1]),
        ('hid', 'dense'),
    ]


def _table_config(config):
    config['LayerName']['act']['table_size'] = 16384
    config['LayerName']['act']['Precision']['table'] = 'fixed<32,8,RND,SAT>'


@pytest.mark.parametrize('name', FUNCTIONS)
def test_a_network_trains_like_keras(tmp_path, name):
    keras.utils.set_random_seed(5)
    model = _model(name)
    # spread the pre-activations over the curved part, both tails and the middle
    model.get_layer('hid').set_weights([np.random.default_rng(5).uniform(-2, 2, (6, 5)), np.linspace(-1.5, 1.5, 5)])
    rng = np.random.default_rng(6)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6, 2)) * 0.3))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=_table_config)
    result = bench.check(name, tier='table', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3


@pytest.mark.parametrize('name', FUNCTIONS)
def test_the_trainable_project_has_the_forward_header_and_a_plain_one_does_not(tmp_path, name):
    from hls4ml.utils import config_from_keras_model

    model = _model(name)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    convert(model, config, tmp_path / 'train').write()
    firmware = tmp_path / 'train' / 'firmware'
    assert (firmware / 'nnet_utils' / 'nnet_activation_extra.h').exists()
    assert '#include "nnet_utils/nnet_activation_extra.h"' in (firmware / 'parameters.h').read_text()
    plain = convert(model, config_from_keras_model(model, granularity='name'), tmp_path / 'plain')
    assert 'nnet_activation_extra.h' not in ' '.join(
        sum((layer.get_attr('include_header', []) for layer in plain.get_layers()), [])
    )


def test_keras_approximate_gelu_is_within_a_millesimal_of_the_exact_table(tmp_path):
    """Only the exact GELU is implemented: the converter sees the name 'gelu' and not the ``approximate`` flag. Keras' tanh
    approximation differs from the exact function by less than 5e-4 (its derivative by less than 2e-3), which this checks
    against the table of the exact one, so a model trained with approximate=True is served to that tolerance."""
    import tensorflow as tf

    x = np.round(np.random.default_rng(3).uniform(-7, 7, 200) * 1024) / 1024
    x_t = tf.constant(x)
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = keras.activations.gelu(x_t, approximate=True)
    slope = tape.gradient(y, x_t).numpy()
    forward = _forward_program(tmp_path, 'gelu', x, 16384)
    derivative = _backward_program(tmp_path, 'gelu', x, np.ones(len(x)), 16384)
    assert np.abs(forward - y.numpy()).max() < 1.2e-3
    assert np.abs(derivative - slope).max() < 3e-3
