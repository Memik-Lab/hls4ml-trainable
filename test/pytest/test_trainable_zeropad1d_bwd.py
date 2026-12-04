"""ZeroPadding1D backward (a part of DWCONV1D-BWD-S, found by trying): the padded border carries no gradient, against Keras.

hls4ml's io_stream flow inserts a ZeroPadding1D before every valid 1D convolution that stands for a same-padded one, so
a same-padded Conv1D, DepthwiseConv1D or SeparableConv1D that has a trained layer in front of it needs the kernel (a
Conv1D that reads the model input needs none: nothing below it is trained). The kernel is the ZeroPadding2D one on a config
of height 1.
"""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_backward(width, channels, left, right, g):
    import tensorflow as tf

    layer = keras.layers.ZeroPadding1D((left, right), dtype='float64')
    x_t = tf.constant(np.zeros((1, width, channels)))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _both(tmp_path, width, channels, left, right, g, grad_packet=None, in_packet=None):
    out_width, n_in, n_out = width + left + right, width * channels, (width + left + right) * channels
    grad_packet, in_packet = grad_packet or channels, in_packet or channels
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/zeropad1d_backprop.h"
#include "autograd/zeropad1d_backprop_stream.h"
struct cfg {{
    static const unsigned in_width = {width};
    static const unsigned out_width = {out_width};
    static const unsigned n_chan = {channels};
    static const unsigned pad_left = {left};
    static const unsigned pad_right = {right};
    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double g_in[{n_out}] = {{{_values(g)}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int i = 0; i < {n_out}; i++) gy[i] = g_in[i];
    nnet::zeropad1d_backpass<cfg>(gy, gxa);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n_out}>(gy, grad_stream);
    nnet::zeropad1d_backpass_stream<cfg>(grad_stream, out_stream);
    autograd::stream_to_array<{n_in}>(out_stream, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('width,channels,left,right', [(8, 3, 1, 1), (7, 2, 2, 0), (5, 4, 0, 3), (6, 1, 2, 3)])
def test_the_crop_equals_keras_and_the_twin_equals_the_array_kernel(tmp_path, width, channels, left, right):
    g = np.random.default_rng(width).uniform(-1, 1, (width + left + right) * channels)
    both = _both(tmp_path, width, channels, left, right, g)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(width, channels, left, right, g), atol=1e-12)


def _model(layer):
    inp = keras.Input((10, 3), name='x')
    h = keras.layers.Dense(3, name='front')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(layer(h))))


@pytest.mark.parametrize(
    'layer',
    [
        keras.layers.Conv1D(4, 3, padding='same', name='conv'),
        keras.layers.DepthwiseConv1D(4, padding='same', name='conv'),
    ],
    ids=['conv1d', 'depthwise_conv1d'],
)
def test_a_same_padded_1d_convolution_after_a_trained_layer_trains_in_io_stream_like_io_parallel_and_keras(tmp_path, layer):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model(layer)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 30)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (30, 2)) * 0.2))
    benches = {
        io_type: Bench(
            tmp_path / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type=io_type
        )
        for io_type in ('io_parallel', 'io_stream')
    }
    plan = plan_backward(benches['io_stream'].hls_model)
    assert 'zeropad1d' in [step.kind.name for step in plan]  # the padding node of io_stream is on the gradient path
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name


def test_the_padding_layer_is_not_in_the_plan_of_io_parallel(tmp_path):
    model = _model(keras.layers.Conv1D(4, 3, padding='same', name='conv'))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj', io_type='io_parallel'))
    assert 'zeropad1d' not in [step.kind.name for step in plan]
