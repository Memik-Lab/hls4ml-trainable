"""DWCONV2D-BWD-P: backward through a DepthwiseConv2D layer (channels-last, io_parallel) and its update, against Keras.

hls4ml's depthwise forward kernel works with a depth multiplier of 1 only, and with the latency strategy only.
"""

import keras
import numpy as np
import pytest
from test_trainable_conv2d_bwd import LR, WIDE, _geometry, _values
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward
from hls4ml.trainable.optimizer_types import derive_scalar_type


def _depthwise_geometry(channels=3, **kwargs):
    return _geometry(channels=channels, filters=channels, **kwargs)  # one filter per channel


def _keras_depthwise_batches(geometry, weights, bias, batches, padding='valid', trained=True, use_bias=True):
    """The oracle: Keras' DepthwiseConv2D in double precision, backward with gradient g, then SGD on the batch mean."""
    import tensorflow as tf

    layer = keras.layers.DepthwiseConv2D(
        (geometry['filt_height'], geometry['filt_width']),
        strides=(geometry['stride_height'], geometry['stride_width']), padding=padding, use_bias=use_bias, dtype='float64',
    )  # fmt: skip
    layer.build((None, geometry['in_height'], geometry['in_width'], geometry['n_chan']))
    layer.set_weights([weights.reshape(layer.kernel.shape)] + ([bias] if use_bias else []))
    optimizer = keras.optimizers.SGD(learning_rate=LR)
    shape = (-1, geometry['in_height'], geometry['in_width'], geometry['n_chan'])
    out_shape = (-1, geometry['out_height'], geometry['out_width'], geometry['n_filt'])
    dx_all = []
    for x, g in batches:
        x_t = tf.constant(x.reshape(shape))
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_t)
            y = layer(x_t)
        g_t = tf.constant(g.reshape(out_shape))
        dx_all.append(tape.gradient(y, x_t, output_gradients=g_t).numpy().reshape(len(x), -1))
        if trained:
            variables = [layer.kernel] + ([layer.bias] if use_bias else [])
            grads = tape.gradient(y, variables, output_gradients=g_t)
            optimizer.apply_gradients([(grad / len(x), variable) for grad, variable in zip(grads, variables)])
    return np.concatenate(dx_all), np.array(layer.kernel).reshape(-1), np.array(layer.bias) if use_bias else None


def _run(tmp_path, geometry, weights, bias, batches, needs_input_grad=True, trained=True, has_bias=True):
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_chan']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    n_weights = geometry['filt_height'] * geometry['filt_width'] * geometry['n_chan']
    n_chan = geometry['n_chan']
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    gx_arg, print_gx = (
        ('gx', f'for (int i = 0; i < {n_in}; i++) printf("%.12f ", (double)gx[i]); printf("\\n");')
        if needs_input_grad
        else ('(char *)0', '')
    )
    calls = []
    for x, g in batches:
        for s in range(size):
            update = 'true' if s == size - 1 else 'false'
            calls.append(
                f'    {{ double x_in[{n_in}] = {{{_values(x[s])}}}; double g_in[{n_out}] = {{{_values(g[s])}}};\n'
                f'      for (int i = 0; i < {n_in}; i++) x[i] = x_in[i];\n'
                f'      for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];\n'
                f'      nnet::depthwise_conv2d_backpass<cfg>(gy, {gx_arg}, x, w, b, {update}, hyper);\n      {print_gx} }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/depthwise_conv2d_backprop.h"
typedef {scalar.cpp} opt_scalar_t;
struct cfg {{
{fields}    static const int n_weights = {n_weights};
    static const int n_bias = {n_chan};
    static const int n_rows = {n_chan};
    static const bool has_bias = {str(has_bias).lower()};
    static const bool trained = {str(trained).lower()};
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {WIDE} weight_t;
    typedef {WIDE} bias_t;
    typedef {WIDE} grad_t;
    {f'typedef {WIDE} in_grad_t;' if needs_input_grad else ''}
    typedef {WIDE} grad_accum_t;
    typedef {WIDE} opt_m_t;
    typedef {WIDE} opt_v_t;
    typedef autograd::Sgd rule_t;
}};
int main() {{
    double w_in[{n_weights}] = {{{_values(weights)}}};
    double b_in[{n_chan}] = {{{_values(bias)}}};
    cfg::weight_t w[{n_weights}];
    cfg::bias_t b[{n_chan}];
    for (int i = 0; i < {n_weights}; i++) w[i] = w_in[i];
    for (int j = 0; j < {n_chan}; j++) b[j] = b_in[j];
    ap_fixed<24, 12> x[{n_in}];
    cfg::grad_t gy[{n_out}];
    {'cfg::in_grad_t gx[%d];' % n_in if needs_input_grad else ''}
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {LR!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int i = 0; i < {n_weights}; i++) printf("%.12f ", (double)w[i]);
    printf("\\n");
    for (int j = 0; j < {n_chan}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
}}
"""
    lines = [np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, source).splitlines()]
    dx = np.array(lines[:-2]) if needs_input_grad else None
    return dx, lines[-2], lines[-1]


def _data(seed, geometry, n_batches, size):
    rng = np.random.default_rng(seed)
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_chan']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    n_weights = geometry['filt_height'] * geometry['filt_width'] * geometry['n_chan']
    weights, bias = rng.uniform(-1, 1, n_weights), rng.uniform(-0.5, 0.5, geometry['n_chan'])
    batches = [
        (np.round(rng.uniform(-2, 2, (size, n_in)) * 1024) / 1024, rng.uniform(-1, 1, (size, n_out)))
        for _ in range(n_batches)
    ]
    return weights, bias, batches


CASES = {
    'valid': dict(kernel=(3, 3)),
    'same': dict(kernel=(3, 3), padding='same'),
    'strided_same': dict(kernel=(3, 3), strides=(2, 2), padding='same'),
    'strided_valid': dict(kernel=(2, 2), strides=(2, 2)),
    'non_square': dict(height=6, width=4, kernel=(3, 2), padding='same'),  # (TF's depthwise needs equal strides)
    'one_by_one': dict(kernel=(1, 1)),
}


@pytest.mark.parametrize('case', list(CASES))
def test_batches_match_keras(tmp_path, case):
    kwargs = CASES[case]
    geometry = _depthwise_geometry(**kwargs)
    weights, bias, batches = _data(0, geometry, 2, 2)
    dx, w, b = _run(tmp_path, geometry, weights, bias, batches)
    want_dx, want_w, want_b = _keras_depthwise_batches(
        geometry, weights, bias, batches, padding=kwargs.get('padding', 'valid')
    )
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)  # the second batch uses the updated weights
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_without_a_bias_the_bias_is_left_alone(tmp_path):
    geometry = _depthwise_geometry(padding='same')
    weights, bias, batches = _data(1, geometry, 1, 4)
    zero = np.zeros_like(bias)
    dx, w, b = _run(tmp_path, geometry, weights, zero, batches, has_bias=False)
    want_dx, want_w, _ = _keras_depthwise_batches(geometry, weights, zero, batches, padding='same', use_bias=False)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, zero, atol=0)


def test_without_an_input_gradient_the_weights_are_still_trained_and_a_frozen_layer_is_not(tmp_path):
    geometry = _depthwise_geometry()
    weights, bias, batches = _data(2, geometry, 1, 2)
    _, w, b = _run(tmp_path, geometry, weights, bias, batches, needs_input_grad=False)
    _, want_w, want_b = _keras_depthwise_batches(geometry, weights, bias, batches)
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)
    dx, w, b = _run(tmp_path, geometry, weights, bias, batches, trained=False)
    want_dx, _, _ = _keras_depthwise_batches(geometry, weights, bias, batches, trained=False)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, weights, atol=1e-9)
    np.testing.assert_allclose(b, bias, atol=1e-9)


def _model(padding='same', strides=1, use_bias=True):
    inp = keras.Input((6, 6, 3), name='x')
    h = keras.layers.DepthwiseConv2D(3, strides=strides, padding=padding, use_bias=use_bias, name='dw')(inp)
    h = keras.layers.Activation('relu', name='act')(h)
    h = keras.layers.Conv2D(4, 1, name='pw')(h)
    h = keras.layers.GlobalAveragePooling2D(name='gap')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def test_a_depthwise_convolution_is_in_the_plan(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan][-1] == ('dw', 'depthwise_conv2d')


def test_a_depth_multiplier_above_one_is_refused_by_the_plan(tmp_path):
    inp = keras.Input((6, 6, 3), name='x')
    h = keras.layers.DepthwiseConv2D(3, depth_multiplier=2, name='dw')(inp)
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    with pytest.raises(BackwardSupportError, match='depth multiplier'):
        plan_backward(convert(model, config, tmp_path / 'prj'))


@pytest.mark.parametrize(
    'name,kwargs',
    [('same', dict()), ('valid', dict(padding='valid')), ('strided', dict(strides=2)), ('no_bias', dict(use_bias=False))],
)  # fmt: skip
def test_depthwise_networks_train_like_keras(tmp_path, name, kwargs):
    compiler()
    keras.utils.set_random_seed(3)
    rng = np.random.default_rng(3)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 3)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 3, 2)) * 0.2))
    bench = Bench(tmp_path, _model(**kwargs), x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4)
    result = bench.check(name, tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'dw/kernel', 'pw/kernel', 'out/kernel'} <= set(result['tensors'])
    assert result['tensors']['dw/kernel']['update'] > 1e-3
    assert ('dw/bias' in result['tensors']) == kwargs.get('use_bias', True)
