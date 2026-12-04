"""CONV2D-BWD-P: backward through a Conv2D layer (channels-last, io_parallel) and its batch-end update, against Keras."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward
from hls4ml.trainable.optimizer_types import derive_scalar_type

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
LR = 0.0625


def _geometry(height=5, width=5, channels=2, filters=3, kernel=(3, 3), strides=(1, 1), padding='valid'):
    kh, kw = kernel
    if padding == 'valid':
        out_h, out_w = (height - kh) // strides[0] + 1, (width - kw) // strides[1] + 1
        pads = (0, 0, 0, 0)
    else:  # TF's 'same': the odd pixel of padding goes to the bottom and the right
        out_h, out_w = -(-height // strides[0]), -(-width // strides[1])
        total_h = max((out_h - 1) * strides[0] + kh - height, 0)
        total_w = max((out_w - 1) * strides[1] + kw - width, 0)
        pads = (total_h // 2, total_h - total_h // 2, total_w // 2, total_w - total_w // 2)
    return dict(
        in_height=height, in_width=width, n_chan=channels, filt_height=kh, filt_width=kw, n_filt=filters,
        stride_height=strides[0], stride_width=strides[1], out_height=out_h, out_width=out_w,
        pad_top=pads[0], pad_bottom=pads[1], pad_left=pads[2], pad_right=pads[3],
    )  # fmt: skip


def _keras_conv_batches(geometry, weights, bias, batches, padding='valid', trained=True):
    """The oracle: Keras' Conv2D in double precision, backward with upstream gradient g, then SGD on the batch mean."""
    import tensorflow as tf

    layer = keras.layers.Conv2D(
        geometry['n_filt'], (geometry['filt_height'], geometry['filt_width']),
        strides=(geometry['stride_height'], geometry['stride_width']), padding=padding, dtype='float64',
    )  # fmt: skip
    layer.build((None, geometry['in_height'], geometry['in_width'], geometry['n_chan']))
    layer.set_weights([weights, bias])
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
            dw, db = tape.gradient(y, [layer.kernel, layer.bias], output_gradients=g_t)
            size = len(x)
            optimizer.apply_gradients([(dw / size, layer.kernel), (db / size, layer.bias)])
    return np.concatenate(dx_all), np.array(layer.kernel), np.array(layer.bias)


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _run(
    tmp_path, geometry, weights, bias, batches, needs_input_grad=True, trained=True, weight_t=WIDE, grad_t=WIDE, accum_t=WIDE
):
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_chan']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    n_weights = geometry['filt_height'] * geometry['filt_width'] * geometry['n_chan'] * geometry['n_filt']
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    in_grad = f'typedef {grad_t} in_grad_t;' if needs_input_grad else ''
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
                f'      nnet::conv2d_backpass<cfg>(gy, {gx_arg}, x, w, b, {update}, hyper);\n      {print_gx} }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/conv2d_backprop.h"
typedef {scalar.cpp} opt_scalar_t;
struct cfg {{
{fields}    static const int n_weights = {n_weights};
    static const int n_bias = {geometry['n_filt']};
    static const int n_rows = {geometry['n_filt']};
    static const bool trained = {str(trained).lower()};
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {weight_t} weight_t;
    typedef {weight_t} bias_t;
    typedef {grad_t} grad_t;
    {in_grad}
    typedef {accum_t} grad_accum_t;
    typedef {accum_t} opt_m_t;
    typedef {accum_t} opt_v_t;
    typedef autograd::Sgd rule_t;
}};
int main() {{
    double w_in[{n_weights}] = {{{_values(weights)}}};
    double b_in[{geometry['n_filt']}] = {{{_values(bias)}}};
    cfg::weight_t w[{n_weights}];
    cfg::bias_t b[{geometry['n_filt']}];
    for (int i = 0; i < {n_weights}; i++) w[i] = w_in[i];
    for (int j = 0; j < {geometry['n_filt']}; j++) b[j] = b_in[j];
    ap_fixed<24, 12> x[{n_in}];
    cfg::grad_t gy[{n_out}];
    {'cfg::in_grad_t gx[%d];' % n_in if needs_input_grad else ''}
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {LR!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int i = 0; i < {n_weights}; i++) printf("%.12f ", (double)w[i]);
    printf("\\n");
    for (int j = 0; j < {geometry['n_filt']}; j++) printf("%.12f ", (double)b[j]);
    printf("\\n");
}}
"""
    lines = [np.array(line.split(), dtype=float) for line in run_cpp(tmp_path, source).splitlines()]
    dx = np.array(lines[:-2]) if needs_input_grad else None
    kernel_shape = (geometry['filt_height'], geometry['filt_width'], geometry['n_chan'], geometry['n_filt'])
    return dx, lines[-2].reshape(kernel_shape), lines[-1]


def _data(seed, geometry, n_batches, size):
    rng = np.random.default_rng(seed)
    kernel_shape = (geometry['filt_height'], geometry['filt_width'], geometry['n_chan'], geometry['n_filt'])
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_chan']
    n_out = geometry['out_height'] * geometry['out_width'] * geometry['n_filt']
    weights, bias = rng.uniform(-1, 1, kernel_shape), rng.uniform(-0.5, 0.5, geometry['n_filt'])
    batches = [
        (np.round(rng.uniform(-2, 2, (size, n_in)) * 1024) / 1024, rng.uniform(-1, 1, (size, n_out)))
        for _ in range(n_batches)
    ]
    return weights, bias, batches


@pytest.mark.parametrize('kernel', [(3, 3), (2, 3), (1, 1), (2, 2)])
def test_one_batch_matches_keras(tmp_path, kernel):
    geometry = _geometry(kernel=kernel)
    weights, bias, batches = _data(0, geometry, 1, 4)
    dx, w, b = _run(tmp_path, geometry, weights, bias, batches)
    want_dx, want_w, want_b = _keras_conv_batches(geometry, weights, bias, batches)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_rectangular_inputs_and_three_batches(tmp_path):
    geometry = _geometry(height=6, width=4, channels=3, filters=2, kernel=(3, 2))
    weights, bias, batches = _data(1, geometry, 3, 2)
    dx, w, b = _run(tmp_path, geometry, weights, bias, batches)
    want_dx, want_w, want_b = _keras_conv_batches(geometry, weights, bias, batches)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)  # later batches use the updated weights
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_without_an_input_gradient_the_weights_are_still_trained_and_a_frozen_layer_is_not(tmp_path):
    geometry = _geometry()
    weights, bias, batches = _data(2, geometry, 1, 2)
    _, w, b = _run(tmp_path, geometry, weights, bias, batches, needs_input_grad=False)
    _, want_w, want_b = _keras_conv_batches(geometry, weights, bias, batches)
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    dx, w, b = _run(tmp_path, geometry, weights, bias, batches, trained=False)
    want_dx, _, _ = _keras_conv_batches(geometry, weights, bias, batches, trained=False)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, weights, atol=1e-9)
    np.testing.assert_allclose(b, bias, atol=1e-9)


def test_narrow_types_stay_close_to_keras(tmp_path):
    narrow = 'ap_fixed<16,6,AP_RND,AP_SAT>'
    geometry = _geometry()
    weights, bias, batches = _data(3, geometry, 2, 4)
    weights, bias = np.round(weights * 1024) / 1024, np.round(bias * 1024) / 1024
    batches = [(x, np.round(g * 1024) / 1024) for x, g in batches]
    dx, w, b = _run(
        tmp_path, geometry, weights, bias, batches, weight_t=narrow, grad_t=narrow, accum_t='ap_fixed<32,12,AP_RND,AP_SAT>'
    )
    want_dx, want_w, want_b = _keras_conv_batches(geometry, weights, bias, batches)
    n_taps = geometry['filt_height'] * geometry['filt_width'] * geometry['n_filt']
    assert (
        np.abs(dx - want_dx).max() <= (n_taps + 4) * 2**-10
    )  # every product is summed in 32 bits: the roundings are at the ends
    assert np.abs(w - want_w).max() <= 4 * 2**-10
    assert np.abs(b - want_b).max() <= 4 * 2**-10


def _cnn():
    inp = keras.Input((6, 6, 2), name='x')
    conv = keras.layers.Conv2D(3, (3, 3), activation='relu', name='conv')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(conv)))


def test_a_convolution_has_a_backward_kernel_in_the_plan(tmp_path):
    model = _cnn()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'),
        ('conv_relu', 'relu'),
        ('conv', 'conv2d'),
    ]


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 2)) * 256) / 256
    teacher = rng.uniform(-1, 1, (6 * 6 * 2, 2)) * 0.2
    y = np.tanh(x @ teacher)
    return Bench(tmp_path_factory.mktemp('conv'), _cnn(), x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4)


def test_a_cnn_trains_like_keras(bench):
    result = bench.check('cnn', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'conv/bias', 'out/kernel'} <= set(result['tensors'])


def test_a_cnn_with_the_resource_strategy_trains_like_keras(tmp_path):
    # the Resource strategy stores the weights transposed ((n_filt, kh * kw * n_chan) for a convolution, (n_out, n_in) for a
    # Dense layer): the kernels read them in that order, so the layout of the dumps (the weight files) is the transposed one
    compiler()
    keras.utils.set_random_seed(1)
    rng = np.random.default_rng(1)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 2, 2)) * 0.2))

    def resource(config):
        config['Model']['Strategy'] = 'Resource'

    bench = Bench(tmp_path, _cnn(), x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4, edit=resource)
    assert bench.hls_model.get_layers()  # written and built
    text = (bench.project / 'firmware' / 'training' / 'trainable_parameters.h').read_text()
    assert text.count('weights_transposed = true') == 2  # the convolution and the Dense layer
    _, out = bench.run('resource', epochs=3, seed=2)
    # the weights files hold the transposed layout: compare with Keras after transposing them back
    dumped = {
        name: np.array([float(v) for v in (out / 'weights_final' / name).read_text().split(',')])
        for name in ('w2.txt', 'w5.txt')
    }
    history = bench.oracle(bench.order(out))[-1]
    conv_kernel = history['conv']['kernel']  # (kh, kw, cin, cout)
    np.testing.assert_allclose(
        dumped['w2.txt'].reshape(3, -1), conv_kernel.reshape(-1, 3).T, atol=1e-4 * np.abs(conv_kernel).max()
    )
