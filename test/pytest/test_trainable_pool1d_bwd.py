"""POOL1D-BWD-P: MaxPooling1D and AveragePooling1D backward, the 2D kernels on a config of height 1, against Keras.

Max pooling sends the gradient of a window to its first maximum (as Keras does) and adds the gradients of windows that
overlap; average pooling divides it by the number of taps inside the input and adds it to every one of them. Taps in the
padding are never the maximum and are not counted (hls4ml's count_pad is false, as in Keras).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32  # the gradients enter the kernel in the 48-bit type (32 fractional bits)


def _geometry(n_in=10, channels=2, pool=2, stride=None, padding='valid'):
    """The pooling1d config of hls4ml: n_in, n_out, n_filt, pool_width, stride_width and the padding on both sides."""
    stride = stride or pool
    if padding == 'valid':
        n_out, pads = (n_in - pool) // stride + 1, (0, 0)
    else:  # TF's 'same': the odd position of padding goes to the right
        n_out = -(-n_in // stride)
        total = max((n_out - 1) * stride + pool - n_in, 0)
        pads = (total // 2, total - total // 2)
    return dict(
        n_in=n_in, n_out=n_out, n_filt=channels, pool_width=pool, stride_width=stride, pad_left=pads[0], pad_right=pads[1]
    )  # fmt: skip


def _keras_backward(kind, geometry, x, g, padding='valid'):
    import tensorflow as tf

    layer_class = keras.layers.MaxPooling1D if kind == 'max' else keras.layers.AveragePooling1D
    layer = layer_class(geometry['pool_width'], strides=geometry['stride_width'], padding=padding, dtype='float64')
    x_t = tf.constant(x.reshape(1, geometry['n_in'], geometry['n_filt']))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _fields(geometry):
    return ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())


def _firmware_backward(tmp_path, kind, geometry, x, g, in_grad_t=WIDE, count_pad=False):
    n_in, n_out = geometry['n_in'] * geometry['n_filt'], geometry['n_out'] * geometry['n_filt']
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    call = 'nnet::maxpool1d_backpass<cfg>(gy, gx, data)' if kind == 'max' else 'nnet::avgpool1d_backpass<cfg>(gy, gx)'
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/{kind}pool1d_backprop.h"
struct cfg {{
{_fields(geometry)}    static const bool count_pad = {str(count_pad).lower()};
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
int main() {{
    double x_in[{n_in}] = {{{values(x)}}};
    double g_in[{n_out}] = {{{values(g)}}};
    ap_fixed<24, 12> data[{n_in}];
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gx[{n_in}];
    for (int i = 0; i < {n_in}; i++) data[i] = x_in[i];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    {call};
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


def _sample(seed, geometry):
    rng = np.random.default_rng(seed)
    n_in, n_out = geometry['n_in'] * geometry['n_filt'], geometry['n_out'] * geometry['n_filt']
    return np.round(rng.uniform(-2, 2, n_in) * 1024) / 1024, rng.uniform(-1, 1, n_out)


CASES = [
    (10, 2, None, 'valid'),
    (11, 3, 2, 'valid'),  # overlapping windows, the last position is not read
    (8, 3, 1, 'valid'),
    (9, 2, None, 'same'),  # a window in the padding
    (10, 3, 2, 'same'),
    (7, 4, 4, 'same'),
]
IDS = ['2', '3_overlapping', '3_stride_1', '2_same', '3_same', '4_same']


@pytest.mark.parametrize('kind', ['max', 'avg'])
@pytest.mark.parametrize('n_in,pool,strides,padding', CASES, ids=IDS)
def test_the_gradient_equals_keras(tmp_path, kind, n_in, pool, strides, padding):
    geometry = _geometry(n_in=n_in, pool=pool, stride=strides, padding=padding)
    x, g = _sample(n_in, geometry)
    got = _firmware_backward(tmp_path, kind, geometry, x, g)
    np.testing.assert_allclose(got, _keras_backward(kind, geometry, x, g, padding), atol=8 * QUANTUM)


def test_ties_go_to_the_first_maximum_as_in_keras(tmp_path):
    geometry = _geometry(n_in=8, channels=1)
    x = np.zeros(8)  # every window is a tie
    g = np.arange(1, 5, dtype=float)
    got = _firmware_backward(tmp_path, 'max', geometry, x, g)
    np.testing.assert_allclose(got, _keras_backward('max', geometry, x, g), atol=QUANTUM)
    np.testing.assert_allclose(got, [1, 0, 2, 0, 3, 0, 4, 0], atol=QUANTUM)


def test_a_negative_maximum_beside_the_padding_is_found(tmp_path):
    geometry = _geometry(n_in=5, channels=1, pool=3, stride=2, padding='same')
    x = -1 - np.arange(5) / 4  # every value is below the zero that padding would be if it were read
    g = np.array([1.0, 2.0, 3.0])
    got = _firmware_backward(tmp_path, 'max', geometry, x, g)
    np.testing.assert_allclose(got, _keras_backward('max', geometry, x, g, 'same'), atol=QUANTUM)


def test_padding_is_counted_when_the_config_says_so(tmp_path):
    geometry = _geometry(n_in=5, channels=1, pool=3, stride=2, padding='same')  # windows at -1..1, 1..3 and 3..5
    g = np.array([3.0, 6.0, 9.0])
    counted = _firmware_backward(tmp_path, 'avg', geometry, np.zeros(5), g, count_pad=True)
    np.testing.assert_allclose(counted, [1.0, 3.0, 2.0, 5.0, 3.0], atol=QUANTUM)  # every window divides by 3
    inside = _firmware_backward(tmp_path, 'avg', geometry, np.zeros(5), g)
    np.testing.assert_allclose(inside, [1.5, 3.5, 2.0, 6.5, 4.5], atol=QUANTUM)  # the two outer windows divide by 2


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    geometry = _geometry(n_in=4, channels=1, pool=4)
    x, g = np.array([0.0, 1.0, 0.5, -1.0]), np.array([6.0])
    got = _firmware_backward(tmp_path, 'max', geometry, x, g, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [0.0, 4.0 - 2**-5, 0.0, 0.0], atol=QUANTUM)
    got = _firmware_backward(tmp_path, 'avg', geometry, x, g, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [1.5] * 4, atol=1e-12)


def _cnn(kind='max', pool=2, strides=None, padding='valid', length=12):
    inp = keras.Input((length, 2), name='x')
    conv = keras.layers.Conv1D(3, 3, padding='same', activation='relu', name='conv')(inp)
    layer_class = keras.layers.MaxPooling1D if kind == 'max' else keras.layers.AveragePooling1D
    pooled = layer_class(pool, strides=strides, padding=padding, name='pool')(conv)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(pooled)))


@pytest.mark.parametrize('kind', ['max', 'avg'])
def test_a_pooling_layer_is_in_the_plan_without_parameters(tmp_path, kind):
    model = _cnn(kind)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('pool', f'{kind}pool1d'), ('conv_relu', 'relu'), ('conv', 'conv1d')
    ]  # fmt: skip


MODELS = {
    'max': dict(kind='max', length=12),
    'max_same_overlapping': dict(kind='max', pool=3, strides=2, padding='same', length=11),
    'avg_same_overlapping': dict(kind='avg', pool=3, strides=2, padding='same', length=11),
}


def data(length):
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, length * 2)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (length * 2, 2)) * 0.1))


@pytest.mark.parametrize('name', list(MODELS))
def test_a_cnn_with_1d_pooling_trains_like_keras(tmp_path, name):
    compiler()
    keras.utils.set_random_seed(0)
    model = _cnn(**MODELS[name])
    x, y = data(MODELS[name]['length'])
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4)
    result = bench.check('cnn', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
