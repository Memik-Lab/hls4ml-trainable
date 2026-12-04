"""ACT-EXTRA-BWD-P: ELU, ThresholdedReLU, softplus, softsign and the hard sigmoid and tanh, backward, against Keras.

hls4ml has a forward kernel for each; the backward multiplies the gradient by the derivative at the pre-activation, with the
branch and the bins of the forward kernel (the test of the forward is the test of the backward). ELU, softplus and softsign
are tables in hls4ml: the tolerance of those is the resolution of the table. The hard sigmoid of hls4ml is
clip(0.2 x + 0.5, 0, 1), not Keras 3's relu6(x + 3) / 6 (a slope of 1/6): the forward of hls4ml differs from Keras there, so
the oracle is the function hls4ml computes. Keras' Activation('hard_tanh') does not compile in hls4ml (its config has no
slope) and is refused.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
TABLE_T = 'ap_fixed<32,8,AP_RND,AP_SAT>'
PARAM_T = 'ap_fixed<18,8,AP_RND,AP_SAT>'
ALPHA, THETA = 0.75, 0.25  # exact in the parameter type, which both the forward and the backward quantize them to
SLOPE = 0.1999969482421875  # 0.2 in hls4ml's slope type, ufixed<16,0>


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _oracle(name, x, g):
    """The gradient of the function that hls4ml's forward computes, by TensorFlow in float64."""
    import tensorflow as tf

    x_t = tf.constant(x)
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = {
            'elu': lambda: keras.layers.ELU(alpha=ALPHA, dtype='float64')(x_t),
            'softplus': lambda: keras.layers.Activation('softplus', dtype='float64')(x_t),
            'softsign': lambda: keras.layers.Activation('softsign', dtype='float64')(x_t),
            'thresholded_relu': lambda: x_t * tf.cast(x_t > THETA, x_t.dtype),
            'hard_sigmoid': lambda: tf.clip_by_value(SLOPE * x_t + 0.5, 0.0, 1.0),
            'hard_tanh': lambda: 2 * tf.clip_by_value(0.5 * x_t + 0.5, 0.0, 1.0) - 1,
        }[name]()
    return tape.gradient(y, x_t, output_gradients=tf.constant(g)).numpy()


# the resolution of a table: half a bin times the largest change of the derivative (the curvature), plus the rounding
# softplus: bin 16 / N, curvature 1/4; softsign: curvature 2 and a kink at 0; ELU: bin 8 / N, the slope comes from the output
def _table_bound(name, table_size):
    return {
        'softplus': 1.05 * 0.25 * (16 / table_size) / 2 + 1e-5,
        'softsign': 1.05 * 2.0 * (16 / table_size) + 1e-5,
        'elu': ALPHA * (8 / table_size) * 1.05 + 1e-4,
    }[name]


def _grid(low=-9.0, high=9.0):
    rng = np.random.default_rng(1)
    inside = np.round(rng.uniform(low, high, 150) * 1024) / 1024
    special = np.array([0.0, 2**-10, -(2**-10), 0.25, -0.25, 1.0, -1.0, 7.999, -7.999, 8.5, -8.5, 20.0, -20.0])
    return np.concatenate([inside, special])


def _backward_program(tmp_path, name, pre, g, table_size=1024, in_grad_t=WIDE, stream=None):
    """The backward kernel on one vector; with ``stream`` (grad packet, input packet) also its stream twin: both results."""
    n = len(pre)
    members = {
        'elu': f'typedef {PARAM_T} param_t; static constexpr double elu_alpha = {ALPHA};',
        'thresholded_relu': f'typedef {PARAM_T} param_t; static constexpr double threshold_theta = {THETA};',
        'softplus': '',
        'softsign': '',
    }
    if name in members:
        config = f"""
struct cfg {{
    static const unsigned n_in = {n};
    static const unsigned table_size = {table_size};
    typedef {TABLE_T} table_t;
    {members[name]}
    typedef {WIDE} grad_t;
    typedef {WIDE} grad_accum_t;
    typedef {in_grad_t} in_grad_t;
}};"""
    else:  # the hard activations: the config is hls4ml's, with slope and shift as static members defined after the struct
        slope, shift = (SLOPE, 0.5) if name == 'hard_sigmoid' else (0.5, 0.5)
        config = f"""
struct cfg {{
    static const unsigned n_in = {n};
    static const ap_ufixed<16, 0> slope;
    static const ap_ufixed<2, 0> shift;
    typedef {WIDE} grad_t;
    typedef {WIDE} grad_accum_t;
    typedef {in_grad_t} in_grad_t;
}};
const ap_ufixed<16, 0> cfg::slope = {slope};
const ap_ufixed<2, 0> cfg::shift = {shift};"""
    header = {
        'elu': 'elu_backprop.h',
        'thresholded_relu': 'thresholded_relu_backprop.h',
        'softplus': 'stock_table_backprop.h',
        'softsign': 'stock_table_backprop.h',
        'hard_sigmoid': 'hard_activation_backprop.h',
        'hard_tanh': 'hard_activation_backprop.h',
    }[name]
    forward = ''
    call = f'nnet::{name}_backpass<cfg>(gy, gx, pre)'
    if name == 'elu':  # the output of hls4ml's own forward kernel is what the backward reads
        config += f"""
struct fwd : nnet::activ_config {{
    static const unsigned n_in = {n};
    static const unsigned table_size = {table_size};
    typedef {TABLE_T} table_t;
}};"""
        forward = f"""
    ap_fixed<24, 10> y[{n}];
    nnet::elu<ap_fixed<24, 10>, {PARAM_T}, ap_fixed<24, 10>, fwd>(pre, {ALPHA}, y);"""
        call = 'nnet::elu_backpass<cfg>(gy, gx, pre, y)'
    includes, twin, show = '', '', 'printf("%.17g ", (double)gx[i]);'
    if stream:
        includes = (
            f'#include "nnet_utils/nnet_types.h"\n#include "autograd/{header.replace("_backprop", "_backprop_stream")}"'
        )
        extra = ', y' if name == 'elu' else ''
        twin = f"""
    typedef nnet::array<{WIDE}, {stream[0]}> grad_pkt_t;
    typedef nnet::array<{WIDE}, {stream[1]}> in_pkt_t;
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    cfg::in_grad_t gs[{n}];
    autograd::array_to_stream<{n}>(gy, grad_stream);
    nnet::{name}_backpass_stream<cfg>(grad_stream, out_stream, pre{extra});
    autograd::stream_to_array<{n}>(out_stream, gs);"""
        show = 'printf("%.17g %.17g\\n", (double)gx[i], (double)gs[i]);'
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_activation.h"
#include "autograd/{header}"
{includes}
{config}
int main() {{
    double pre_in[{n}] = {{{_values(pre)}}};
    double g_in[{n}] = {{{_values(g)}}};
    ap_fixed<24, 10> pre[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; gy[i] = g_in[i]; }}{forward}
    {call};{twin}
    for (int i = 0; i < {n}; i++) {{ {show} }}
}}
"""
    out = run_cpp(tmp_path, source)
    if stream:
        return np.array([line.split() for line in out.splitlines()], dtype=float)
    return np.array(out.split(), dtype=float)


@pytest.mark.parametrize('name', ['softplus', 'softsign', 'elu'])
@pytest.mark.parametrize('table_size', [16384, 1024])
def test_a_table_derivative_is_within_its_resolution_of_keras(tmp_path, name, table_size):
    pre = _grid()
    g = np.random.default_rng(2).uniform(-1, 1, len(pre))
    got = _backward_program(tmp_path, name, pre, g, table_size)
    bound = _table_bound(name, table_size) * np.abs(g)
    # beyond the table the forward is clamped to its last entry, and so is the derivative: the slope there (softplus and
    # ELU: e^-8 times 0.75 at most; softsign: 0.012) against that of the function
    tail = {'softplus': 4e-4, 'softsign': 0.013, 'elu': 3e-4}[name]
    bound = np.where(np.abs(pre) >= 8, tail * np.abs(g), bound)
    if name == 'elu':  # at exactly 0 the forward takes the linear branch (slope 1); Keras' derivative there is alpha
        bound = np.where(pre == 0, 1.0, bound)
    assert (np.abs(got - _oracle(name, pre, g)) <= bound).all()


@pytest.mark.parametrize('name', ['softplus', 'softsign'])
def test_the_slope_of_an_element_is_read_from_the_bin_of_the_forward(tmp_path, name):
    """The forward reads entry int(x N / 16) + N / 2, clamped: the same bin gives the same slope, and 0 is one bin with
    the small values on both sides of it (the truncation is toward zero)."""
    n = 64  # bins of 0.25
    inputs = np.array([0.01, 0.2, -0.01, -0.2, 0.25, 0.4, -0.25, -0.4, 7.9, 12.0, -8.1, -12.0])
    got = _backward_program(tmp_path, name, inputs, np.ones(len(inputs)), table_size=n)
    assert got[0] == got[1] == got[2] == got[3]  # (-0.25, 0.25): the bin of 0
    assert got[4] == got[5] and got[6] == got[7] and got[4] != got[0]
    assert got[8] == got[9] and got[10] == got[11]  # clamped to the last bins: 7.9 reads entry 63, -8.1 and -12 entry 0


def test_elu_passes_the_gradient_unchanged_where_the_input_is_not_negative(tmp_path):
    """At exactly 0 too: hls4ml's forward takes the linear branch for x >= 0 (Keras' derivative at 0 is alpha: the two
    agree for alpha = 1, the default of Activation('elu'))."""
    pre = np.array([0.0, 2**-8, 1.5, 6.0])
    g = np.array([0.5, -0.25, 1.0, -0.125])
    np.testing.assert_allclose(_backward_program(tmp_path, 'elu', pre, g), g, atol=1e-12)


def test_elu_uses_the_negative_branch_for_a_small_negative_input_whose_output_is_zero(tmp_path):
    """The first bin of hls4ml's table gives y = 0 for x in (-0.0078, 0): only the input tells it from a positive one."""
    got = _backward_program(tmp_path, 'elu', np.array([-(2**-10)]), np.array([1.0]), table_size=1024)
    np.testing.assert_allclose(got, [ALPHA], atol=2e-3)


@pytest.mark.parametrize('name', ['thresholded_relu', 'hard_sigmoid', 'hard_tanh'])
def test_a_piecewise_linear_derivative_equals_the_oracle(tmp_path, name):
    pre = _grid(-4.0, 4.0)
    pre = pre[(np.abs(pre - THETA) > 2**-6) & (np.abs(np.abs(pre) - 1) > 2**-6) & (np.abs(np.abs(pre - 0.0) - 2.5) > 2**-6)]
    g = np.random.default_rng(3).uniform(-1, 1, len(pre))
    got = _backward_program(tmp_path, name, pre, g)
    np.testing.assert_allclose(got, _oracle(name, pre, g), atol=1e-4)
    assert (got == 0).any() and (got != 0).any()  # both sides of the knees are in the sample


def test_a_value_at_a_limit_counts_as_clipped(tmp_path):
    """hls4ml's forward gives 0 at x = theta (it tests x > theta); the hard activations clip at 0 and 1 of the line: with
    slope 0.5 and shift 0.5 the hard tanh has its knees at x = -1 and 1, where the gradient is dropped."""
    got = _backward_program(tmp_path, 'thresholded_relu', np.array([THETA, THETA + 2**-6]), np.ones(2))
    np.testing.assert_allclose(got, [0.0, 1.0], atol=1e-12)
    got = _backward_program(tmp_path, 'hard_tanh', np.array([-1.0, 1.0, -1 + 2**-6, 1 - 2**-6]), np.ones(4))
    np.testing.assert_allclose(got, [0.0, 0.0, 1.0, 1.0], atol=1e-12)


@pytest.mark.parametrize('name', ['elu', 'thresholded_relu', 'softplus', 'hard_sigmoid'])
def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path, name):
    got = _backward_program(tmp_path, name, np.array([1.0]), np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    assert abs(got[0]) <= 4.0  # saturated into +-4, not wrapped


TIERS = {'thresholded_relu': 'wide', 'hard_sigmoid': 'wide', 'prelu': 'wide'}  # the others are tables
LAYERS = {
    'elu': lambda: keras.layers.ELU(alpha=ALPHA, name='act'),
    'softplus': lambda: keras.layers.Activation('softplus', name='act'),
    'softsign': lambda: keras.layers.Activation('softsign', name='act'),
    'thresholded_relu': lambda: keras.layers.ReLU(threshold=THETA, name='act'),
    'prelu': lambda: keras.layers.PReLU(name='act'),
    'hard_sigmoid': lambda: keras.layers.Activation('hard_sigmoid', name='act'),
}


@keras.saving.register_keras_serializable(package='trainable_tests')
class HlsHardSigmoid(keras.layers.Layer):
    """hls4ml's hard sigmoid, clip(0.2 x + 0.5, 0, 1) with its slope type: the function its forward computes."""

    def call(self, x):
        return keras.ops.clip(SLOPE * x + 0.5, 0.0, 1.0)


def _model(name, reference=False):
    inp = keras.Input((6,), name='x')
    h = keras.layers.Dense(5, name='hid')(inp)
    if reference and name == 'hard_sigmoid':  # hls4ml's hard sigmoid: Keras 3's has the slope 1/6
        h = HlsHardSigmoid(name='act')(h)
    else:
        h = LAYERS[name]()(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


@pytest.mark.parametrize('name', LAYERS)
def test_the_activation_is_in_the_plan(tmp_path, name):
    model = _model(name)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [('out', 'dense'), ('act', name), ('hid', 'dense')]


def test_keras_hard_tanh_is_refused_because_hls4ml_cannot_build_it(tmp_path):
    inp = keras.Input((6,), name='x')
    h = keras.layers.Activation('hard_tanh', name='act')(keras.layers.Dense(5, name='hid')(inp))
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(h))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    with pytest.raises(BackwardSupportError, match="Activation\\('hard_tanh'\\)"):
        plan_backward(hls_model)
    with pytest.raises(BackwardSupportError, match='hard_tanh'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()


def _table_config(config):
    config['LayerName']['act']['table_size'] = 16384
    config['LayerName']['act']['Precision']['table'] = 'fixed<32,8,RND,SAT>'


def trained_model(name):
    keras.utils.set_random_seed(5)
    model = _model(name)
    # spread the pre-activations over the knees and the tails
    model.get_layer('hid').set_weights([np.random.default_rng(5).uniform(-2, 2, (6, 5)), np.linspace(-1.5, 1.5, 5)])
    if name == 'prelu':  # the slopes start at zero in Keras, which makes the layer a ReLU
        model.get_layer('act').set_weights([np.random.default_rng(7).uniform(0.1, 0.5, 5)])
    reference = _model(name, reference=True)
    reference.set_weights(model.get_weights())
    return model, reference


def data():
    rng = np.random.default_rng(6)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (6, 2)) * 0.3))


@pytest.mark.parametrize('name', LAYERS)
def test_a_network_trains_like_keras(tmp_path, name):
    model, reference = trained_model(name)
    x, y = data()
    bench = Bench(
        tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=_table_config, reference=reference
    )
    result = bench.check(name, tier=TIERS.get(name, 'table'), epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
    if name == 'prelu':
        assert result['tensors']['act/kernel']['update'] > 1e-3  # the slopes move


@pytest.mark.parametrize('optimizer', [{'name': 'SGD', 'learning_rate': 2**-5}, {'name': 'Adam', 'learning_rate': 2**-6}])
def test_the_slopes_of_a_prelu_train_like_keras_with_each_rule(tmp_path, optimizer):
    model, reference = trained_model('prelu')
    x, y = data()
    bench = Bench(tmp_path, model, x, y, optimizer, batch_size=4, edit=_table_config, reference=reference)
    result = bench.check('prelu_rule', tier='wide' if optimizer['name'] == 'SGD' else 'narrow', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['act/kernel']['update'] > 1e-3


def test_a_frozen_prelu_keeps_its_slopes_and_passes_the_gradient_on(tmp_path):
    model, reference = trained_model('prelu')
    reference.get_layer('act').trainable = False
    x, y = data()

    def freeze(config):
        _table_config(config)
        config['LayerName']['act']['Trainable'] = False

    bench = Bench(
        tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, edit=freeze, reference=reference
    )
    result = bench.check('frozen', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['act/kernel']['update'] == 0
    assert result['tensors']['hid/kernel']['update'] > 1e-3  # the layer before it still gets its gradient through the slopes


def test_a_prelu_with_shared_axes_is_refused(tmp_path):
    inp = keras.Input((4, 3), name='x')
    h = keras.layers.Dense(3, name='hid')(inp)
    h = keras.layers.PReLU(shared_axes=[1], name='act')(h)  # one slope per channel, not per element
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    with pytest.raises(BackwardSupportError, match='shared axes'):
        plan_backward(hls_model)
    with pytest.raises(BackwardSupportError, match='shared axes'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()
