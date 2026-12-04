"""RELU6-BWD-P: backward through ReLU6 (io_parallel), against Keras.

hls4ml's Vivado backend has a forward kernel for ``Activation('relu6')`` only: ``ReLU(max_value=6)`` becomes a ClippedReLU
layer that has no forward kernel upstream (the generated project does not compile), so it is not served here.
"""

import keras
import numpy as np
from trainable_harness import Bench
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_relu6_backward(pre, g):
    """The oracle: Keras' relu6, backward with upstream gradient g."""
    import tensorflow as tf

    x = tf.constant(pre)
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = keras.layers.Activation('relu6', dtype='float64')(x)
    return tape.gradient(y, x, output_gradients=tf.constant(g)).numpy()


def _run_relu6(tmp_path, pre, g, in_grad_t=WIDE, pre_t='ap_fixed<24,10,AP_RND,AP_SAT>'):
    n = len(pre)
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/relu6_backprop.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
int main() {{
    double pre_in[{n}] = {{{_values(pre)}}};
    double g_in[{n}] = {{{_values(g)}}};
    {pre_t} pre[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; gy[i] = g_in[i]; }}
    nnet::relu6_backpass<cfg>(gy, gx, pre);
    for (int i = 0; i < {n}; i++) printf("%.12f ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, src).split(), dtype=float)


def test_the_gradient_passes_between_0_and_6(tmp_path):
    # includes both corners, exactly 0 and exactly 6: Keras' derivative is 0 at both
    pre = np.array([-2.0, 0.0, 0.001, 0.5, 3.0, 5.999, 6.0, 6.001, 9.0])
    g = np.array([1.0, 2.0, 3.0, -4.0, 0.25, -0.75, 1.5, 2.5, -1.0])
    got = _run_relu6(tmp_path, pre, g)
    np.testing.assert_allclose(got, _keras_relu6_backward(pre, g), atol=1e-12)
    assert list(got != 0) == [False, False, True, True, True, True, False, False, False]


def test_random_values_match_keras(tmp_path):
    rng = np.random.default_rng(0)
    pre = np.round(rng.uniform(-3, 9, 40) * 1024) / 1024
    g = rng.uniform(-1, 1, 40)
    np.testing.assert_allclose(_run_relu6(tmp_path, pre, g), _keras_relu6_backward(pre, g), atol=1e-9)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    pre, g = np.array([1.0, -1.0, 7.0, 2.0]), np.array([6.0, 6.0, 6.0, -6.0])
    got = _run_relu6(tmp_path, pre, g, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, [4.0 - 2**-5, 0.0, 0.0, -4.0], atol=1e-12)


def _model():
    inp = keras.Input((6,), name='x')
    h = keras.layers.Dense(5, name='hid')(inp)
    h = keras.layers.Activation('relu6', name='act')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def test_the_relu6_activation_is_in_the_plan(tmp_path):
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [('out', 'dense'), ('act', 'relu6'), ('hid', 'dense')]


def test_a_network_with_relu6_trains_like_keras(tmp_path):
    keras.utils.set_random_seed(5)
    model = _model()
    # large first-layer weights spread the pre-activations over both saturated sides and the linear part
    model.get_layer('hid').set_weights([np.random.default_rng(5).uniform(-4, 4, (6, 5)), np.full(5, 3.0)])
    rng = np.random.default_rng(6)
    x = np.round(rng.uniform(-1, 1, (8, 6)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6, 2)) * 0.3))
    pre = x @ model.get_layer('hid').get_weights()[0] + 3.0
    assert (pre > 6).any() and (pre < 0).any() and ((pre > 0) & (pre < 6)).any()  # all three regions are exercised
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4)
    result = bench.check('relu6', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['hid/kernel']['update'] > 1e-3
