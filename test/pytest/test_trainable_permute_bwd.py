"""PERMUTE-BWD-P: Permute backward (hls4ml's Transpose layer), the gradient goes back through the permutation, against Keras.

The forward pass of hls4ml reads output element o from input element ``transfer_idx(o)``; the kernel writes the gradient of
o there. A permutation reads every input element once, so nothing is added and nothing is saved.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward
from hls4ml.utils.transpose_utils import transpose_config_gen

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32


def transpose_config(shape, perm):
    """The config of hls4ml's Transpose layer as its template writes it (shape: the input shape without the batch)."""
    conf = transpose_config_gen('cfg', tuple(shape), tuple(perm))
    return f"""
struct cfg_base {{
    static const unsigned dims = {conf['dims']};
    static const unsigned N = {conf['N']};
    static const unsigned* const from_shape;
    static const unsigned* const to_shape;
    static const unsigned* const perm;
    static const unsigned* const perm_strides;
}};
unsigned cfg_from_shape[{conf['dims']}] = {{{conf['from_shape']}}};
unsigned cfg_to_shape[{conf['dims']}] = {{{conf['to_shape']}}};
unsigned cfg_perm[{conf['dims']}] = {{{conf['perm']}}};
unsigned cfg_perm_strides[{conf['dims']}] = {{{conf['perm_strides']}}};
const unsigned* const cfg_base::from_shape = cfg_from_shape;
const unsigned* const cfg_base::to_shape = cfg_to_shape;
const unsigned* const cfg_base::perm = cfg_perm;
const unsigned* const cfg_base::perm_strides = cfg_perm_strides;
"""


def _keras_backward(shape, perm, g):
    """``perm`` is hls4ml's (without the batch axis, from 0); Keras' Permute counts from 1."""
    import tensorflow as tf

    layer = keras.layers.Permute([p + 1 for p in perm], dtype='float64')
    x_t = tf.constant(np.zeros((1, *shape)))
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        y = layer(x_t)
    return tape.gradient(y, x_t, output_gradients=tf.constant(g.reshape(y.shape))).numpy().ravel()


def _firmware_backward(tmp_path, shape, perm, g, in_grad_t=WIDE):
    n = int(np.prod(shape))
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/permute_backprop.h"
{transpose_config(shape, perm)}
struct cfg : cfg_base {{
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
int main() {{
    double g_in[{n}] = {{{values}}};
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}];
    for (int j = 0; j < {n}; j++) gy[j] = g_in[j];
    nnet::permute_backpass<cfg>(gy, gx);
    for (int i = 0; i < {n}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


CASES = {
    'transpose_2d': ((5, 3), (1, 0)),
    'three_axes_rotate': ((4, 3, 2), (1, 2, 0)),
    'three_axes_rotate_back': ((4, 3, 2), (2, 0, 1)),
    'swap_last_two': ((3, 4, 5), (0, 2, 1)),
    'swap_first_two': ((3, 4, 5), (1, 0, 2)),
    'reverse': ((2, 3, 4), (2, 1, 0)),
    'identity': ((3, 4), (0, 1)),
    'with_a_unit_axis': ((1, 6, 2), (2, 1, 0)),
}


@pytest.mark.parametrize('name', list(CASES))
def test_the_gradient_equals_keras(tmp_path, name):
    shape, perm = CASES[name]
    g = np.random.default_rng(len(name)).uniform(-1, 1, int(np.prod(shape)))
    np.testing.assert_allclose(_firmware_backward(tmp_path, shape, perm, g), _keras_backward(shape, perm, g), atol=QUANTUM)


def test_every_gradient_value_arrives_exactly_once(tmp_path):
    shape, perm = (3, 4, 2), (1, 2, 0)
    g = np.arange(1.0, 25.0)
    got = _firmware_backward(tmp_path, shape, perm, g)
    assert sorted(got) == sorted(g)  # a permutation: the same values in another order, none lost or added
    assert not np.array_equal(got, g)


def test_the_gradient_is_converted_to_the_type_of_the_layer_below(tmp_path):
    got = _firmware_backward(
        tmp_path, (2, 2), (1, 0), np.array([6.0, -6.0, 1.0, 0.5]), in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>'
    )
    np.testing.assert_allclose(got, [4.0 - 2**-5, 1.0, -4.0, 0.5], atol=1e-12)


def _model(perm=(2, 1)):
    """A trained layer, the permutation, a ReLU and a Dense layer. The ReLU keeps hls4ml from folding the permutation into
    the weights of the Dense layer (RemoveTransposeBeforeFlatten does that in io_parallel for Transpose, Flatten, Dense)."""
    inp = keras.Input((6, 4), name='x')
    hidden = keras.layers.Dense(5, name='hid')(inp)
    permuted = keras.layers.Permute(perm, name='permute')(hidden)
    activated = keras.layers.Activation('relu', name='act')(permuted)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(activated)))


def _model_3d():
    inp = keras.Input((4, 4, 2), name='x')
    conv = keras.layers.Conv2D(3, 3, padding='same', name='conv')(inp)
    permuted = keras.layers.Permute((3, 1, 2), name='permute')(conv)
    activated = keras.layers.Activation('relu', name='act')(permuted)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(activated)))


MODELS = {'tokens_to_features': (_model, 6 * 4, 'hid'), 'channels_first': (_model_3d, 4 * 4 * 2, 'conv')}


@pytest.mark.parametrize('name', list(MODELS))
def test_a_permute_layer_is_in_the_plan_without_parameters(tmp_path, name):
    build, _, first = MODELS[name]
    model = build()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan][:3] == [
        ('out', 'dense'),
        ('act', 'relu'),
        ('permute', 'permute'),
    ]
    assert plan[-1].layer.name == first


def data(features):
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, features)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (features, 2)) * 0.1))


@pytest.mark.parametrize('name', list(MODELS))
def test_a_model_with_permute_trains_like_keras(tmp_path, name):
    compiler()
    build, features, first = MODELS[name]
    keras.utils.set_random_seed(0)
    x, y = data(features)
    bench = Bench(tmp_path, build(), x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4)
    result = bench.check('permute', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {f'{first}/kernel', 'out/kernel'} <= set(result['tensors'])


def test_hls4ml_folds_a_permutation_before_a_flatten_into_the_next_dense_layer_in_io_parallel_only(tmp_path):
    """Upstream's RemoveTransposeBeforeFlatten (io_parallel) removes the Transpose of Transpose, Flatten, Dense and permutes
    the weights of the Dense layer: no Permute reaches the training, and that layer trains in the permuted layout."""
    inp = keras.Input((6, 4), name='x')
    hidden = keras.layers.Dense(5, name='hid')(inp)
    flat = keras.layers.Flatten(name='flat')(keras.layers.Permute((2, 1), name='permute')(hidden))
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(flat))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    names = {io_type: [layer.name for layer in convert(model, config, tmp_path / io_type, io_type=io_type).get_layers()]
             for io_type in ('io_parallel', 'io_stream')}  # fmt: skip
    assert 'permute' not in names['io_parallel']
    assert 'permute' in names['io_stream']
