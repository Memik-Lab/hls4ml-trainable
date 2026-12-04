"""CONV1D-BWD-P: backward through a Conv1D layer (channels-last, io_parallel) and its batch-end update, against Keras.

The kernel is the Conv2D kernel on a Conv1D config seen as a Conv2D config of height 1 (autograd/conv1d_backprop.h), so what
the tests ask is that the 1D geometry (same and valid padding, strides, one-tap kernels, the Resource layout) comes out as
Keras'. A dilation is not read by the kernel and is refused at plan time.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward
from hls4ml.trainable.optimizer_types import derive_scalar_type

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
LR = 0.0625


def _geometry(width=9, channels=2, filters=3, kernel=3, stride=1, padding='valid'):
    if padding == 'valid':
        out_w, pad_left, pad_right = (width - kernel) // stride + 1, 0, 0
    else:  # TF's 'same': the odd pixel of padding goes to the right
        out_w = -(-width // stride)
        total = max((out_w - 1) * stride + kernel - width, 0)
        pad_left, pad_right = total // 2, total - total // 2
    return dict(
        in_width=width, n_chan=channels, filt_width=kernel, n_filt=filters, stride_width=stride, out_width=out_w,
        pad_left=pad_left, pad_right=pad_right, padding=padding,
    )  # fmt: skip


def _keras_conv_batches(geometry, weights, bias, batches, trained=True):
    """The oracle: Keras' Conv1D in double precision, backward with upstream gradient g, then SGD on the batch mean."""
    import tensorflow as tf

    layer = keras.layers.Conv1D(
        geometry['n_filt'], geometry['filt_width'], strides=geometry['stride_width'], padding=geometry['padding'],
        dtype='float64',
    )  # fmt: skip
    layer.build((None, geometry['in_width'], geometry['n_chan']))
    layer.set_weights([weights, bias])
    optimizer = keras.optimizers.SGD(learning_rate=LR)
    dx_all = []
    for x, g in batches:
        x_t = tf.constant(x.reshape(-1, geometry['in_width'], geometry['n_chan']))
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_t)
            y = layer(x_t)
        g_t = tf.constant(g.reshape(-1, geometry['out_width'], geometry['n_filt']))
        dx_all.append(tape.gradient(y, x_t, output_gradients=g_t).numpy().reshape(len(x), -1))
        if trained:
            dw, db = tape.gradient(y, [layer.kernel, layer.bias], output_gradients=g_t)
            optimizer.apply_gradients([(dw / len(x), layer.kernel), (db / len(x), layer.bias)])
    return np.concatenate(dx_all), np.array(layer.kernel), np.array(layer.bias)


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _fields(geometry):
    return ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items() if key != 'padding')


def _run(tmp_path, geometry, weights, bias, batches, needs_input_grad=True, trained=True):
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    n_in = geometry['in_width'] * geometry['n_chan']
    n_out = geometry['out_width'] * geometry['n_filt']
    n_weights = geometry['filt_width'] * geometry['n_chan'] * geometry['n_filt']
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
                f'      nnet::conv1d_backpass<cfg>(gy, {gx_arg}, x, w, b, {update}, hyper);\n      {print_gx} }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/conv1d_backprop.h"
typedef {scalar.cpp} opt_scalar_t;
struct cfg {{
{_fields(geometry)}    static const int n_weights = {n_weights};
    static const int n_bias = {geometry['n_filt']};
    static const int n_rows = {geometry['n_filt']};
    static const bool trained = {str(trained).lower()};
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {WIDE} weight_t; typedef {WIDE} bias_t; typedef {WIDE} grad_t;
    {f'typedef {WIDE} in_grad_t;' if needs_input_grad else ''}
    typedef {WIDE} grad_accum_t; typedef {WIDE} opt_m_t; typedef {WIDE} opt_v_t;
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
    kernel_shape = (geometry['filt_width'], geometry['n_chan'], geometry['n_filt'])
    return dx, lines[-2].reshape(kernel_shape), lines[-1]


def _data(seed, geometry, n_batches, size):
    rng = np.random.default_rng(seed)
    kernel_shape = (geometry['filt_width'], geometry['n_chan'], geometry['n_filt'])
    n_in = geometry['in_width'] * geometry['n_chan']
    n_out = geometry['out_width'] * geometry['n_filt']
    weights, bias = rng.uniform(-1, 1, kernel_shape), rng.uniform(-0.5, 0.5, geometry['n_filt'])
    batches = [
        (np.round(rng.uniform(-2, 2, (size, n_in)) * 1024) / 1024, rng.uniform(-1, 1, (size, n_out)))
        for _ in range(n_batches)
    ]
    return weights, bias, batches


CASES = [
    dict(kernel=3),
    dict(kernel=2),
    dict(kernel=1),
    dict(kernel=3, padding='same'),
    dict(kernel=4, padding='same'),
    dict(kernel=3, stride=2),
    dict(kernel=3, stride=2, padding='same'),
    dict(kernel=5, width=7, stride=3, padding='same'),
]


@pytest.mark.parametrize('case', CASES, ids=lambda c: '_'.join(f'{k}{v}' for k, v in c.items()))
def test_one_batch_matches_keras(tmp_path, case):
    geometry = _geometry(**case)
    weights, bias, batches = _data(0, geometry, 1, 4)
    dx, w, b = _run(tmp_path, geometry, weights, bias, batches)
    want_dx, want_w, want_b = _keras_conv_batches(geometry, weights, bias, batches)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
    np.testing.assert_allclose(w, want_w, atol=1e-6)
    np.testing.assert_allclose(b, want_b, atol=1e-6)


def test_three_batches_use_the_updated_weights(tmp_path):
    geometry = _geometry(width=6, channels=3, filters=2, kernel=2, padding='same')
    weights, bias, batches = _data(1, geometry, 3, 2)
    dx, w, b = _run(tmp_path, geometry, weights, bias, batches)
    want_dx, want_w, want_b = _keras_conv_batches(geometry, weights, bias, batches)
    np.testing.assert_allclose(dx, want_dx, atol=1e-6)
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


def _cnn(padding='valid', strides=1, kernel=3, use_bias=True):
    inp = keras.Input((10, 2), name='x')
    conv = keras.layers.Conv1D(
        3, kernel, strides=strides, padding=padding, use_bias=use_bias, activation='relu', name='conv'
    )(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(conv)))


def test_a_convolution_has_a_backward_kernel_in_the_plan(tmp_path):
    model = _cnn()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('conv_relu', 'relu'), ('conv', 'conv1d')
    ]  # fmt: skip


def _train(tmp_path, model, io_type='io_parallel', edit=None, name='cnn'):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    n_in = int(np.prod(model.input_shape[1:]))
    x = np.round(rng.uniform(-1, 1, (8, n_in)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (n_in, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type=io_type, edit=edit)
    result = bench.check(name, tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    return bench, result


@pytest.mark.parametrize(
    'kwargs',
    [dict(), dict(padding='same'), dict(strides=2), dict(strides=2, padding='same', kernel=4), dict(use_bias=False)],
    ids=['valid', 'same', 'strided', 'strided_same_even_kernel', 'no_bias'],
)
def test_a_cnn_trains_like_keras(tmp_path, kwargs):
    _, result = _train(tmp_path, _cnn(**kwargs))
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
    assert ('conv/bias' in result['tensors']) == kwargs.get('use_bias', True)


def test_a_cnn_with_the_resource_strategy_trains_like_keras(tmp_path):
    # the Resource strategy stores the kernel transposed, (n_filt, filt_width * n_chan): the harness reads it back
    def resource(config):
        config['Model']['Strategy'] = 'Resource'

    bench, result = _train(tmp_path, _cnn(), edit=resource)
    assert (bench.project / 'firmware' / 'training' / 'trainable_parameters.h').read_text().count(
        'weights_transposed = true'
    ) == 2
    assert 'conv/kernel' in result['tensors']


def test_a_dilated_convolution_is_refused_before_a_file_is_written(tmp_path):
    # hls4ml cannot convert most dilated convolutions (the attribute is set by hand, as for Conv2D)
    inp = keras.Input((10, 2), name='x')
    model = keras.Model(inp, keras.layers.Conv1D(2, 3, name='dilated')(inp))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj')
    next(layer for layer in hls_model.get_layers() if layer.name == 'dilated').set_attr('dilation', 2)
    with pytest.raises(BackwardSupportError, match='dilated.*dilation'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()
