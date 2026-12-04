"""GAP1D-BWD-P: global average pooling 1D spreads the gradient of a channel uniformly over the tokens, against Keras.

Global max pooling 1D has a kernel of its own (GMP1D-BWD-P, test_trainable_gmp1d_bwd.py); the plan picks it by the pooling
operation.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32


def _keras_backward(tokens, channels, g, keepdims=False):
    import tensorflow as tf

    layer = keras.layers.GlobalAveragePooling1D(keepdims=keepdims, dtype='float64')
    x_t = tf.constant(np.zeros((1, tokens, channels)))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, tokens, channels, g, in_grad_t=WIDE):
    n_in = tokens * channels
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/gap1d_backprop.h"
struct cfg {{
    static const unsigned n_in = {tokens};
    static const unsigned n_filt = {channels};
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
int main() {{
    double g_in[{channels}] = {{{values}}};
    cfg::grad_t gy[{channels}];
    cfg::in_grad_t gx[{n_in}];
    for (int c = 0; c < {channels}; c++) gy[c] = g_in[c];
    nnet::gap1d_backpass<cfg>(gy, gx);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


@pytest.mark.parametrize(
    'tokens,channels', [(8, 3), (7, 2), (1, 4), (30, 1)], ids=['8x3', '7x2_odd', '1_token', '30_tokens']
)
def test_the_gradient_equals_keras(tmp_path, tokens, channels):
    g = np.random.default_rng(tokens).uniform(-1, 1, channels)
    np.testing.assert_allclose(
        _firmware_backward(tmp_path, tokens, channels, g), _keras_backward(tokens, channels, g), atol=QUANTUM
    )


def test_keepdims_does_not_change_the_values():
    g = np.array([0.5, -0.25])
    np.testing.assert_allclose(_keras_backward(3, 2, g, keepdims=True), _keras_backward(3, 2, g), atol=0)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    got = _firmware_backward(tmp_path, 4, 1, np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [1.5] * 4, atol=1e-12)
    got = _firmware_backward(tmp_path, 1, 1, np.array([6.0]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5], atol=1e-12)


def _model(keepdims=False, pooling=None):
    inp = keras.Input((10, 2), name='x')
    conv = keras.layers.Conv1D(4, 3, padding='same', activation='relu', name='conv')(inp)
    pooled = (pooling or keras.layers.GlobalAveragePooling1D(keepdims=keepdims, name='gap'))(conv)
    return keras.Model(
        inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(pooled) if keepdims else pooled)
    )


@pytest.mark.parametrize('keepdims', [False, True])
def test_global_average_pooling_1d_is_in_the_plan(tmp_path, keepdims):
    model = _model(keepdims)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('gap', 'gap1d'), ('conv_relu', 'relu'), ('conv', 'conv1d')
    ]  # fmt: skip


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_global_max_pooling_1d_is_served_by_its_own_kernel(tmp_path, io_type):
    model = _model(pooling=keras.layers.GlobalMaxPooling1D(name='gmp'))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj', io_type=io_type))
    assert [(step.layer.name, step.kind.name) for step in plan][1] == ('gmp', 'gmp1d')  # test_trainable_gmp1d_bwd.py


@pytest.mark.parametrize('keepdims', [False, True])
def test_a_cnn_with_global_average_pooling_1d_trains_like_keras(tmp_path, keepdims):
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 20)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (20, 2)) * 0.2))
    bench = Bench(tmp_path, _model(keepdims), x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4)
    result = bench.check('cnn1d', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'out/kernel'} <= set(result['tensors'])
