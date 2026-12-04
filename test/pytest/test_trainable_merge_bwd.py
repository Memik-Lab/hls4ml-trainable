"""MERGE-OTHER-BWD-P and MAXMIN-BWD-P: Subtract, Multiply, Average, Dot, Concatenate, Maximum and Minimum backward, against
Keras.

Each product and each half is formed exactly and converted once into the type of the gradient of the input it goes to.
Maximum and Minimum send the whole gradient to the input that was chosen and, where the two are equal, to the first input
(the rule of Keras and TensorFlow, as MaxPooling's first maximum).
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'
QUANTUM = 2**-32


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_layer(op, axis=-1):
    return {
        'subtract': keras.layers.Subtract,
        'multiply': keras.layers.Multiply,
        'average': keras.layers.Average,
        'maximum': keras.layers.Maximum,
        'minimum': keras.layers.Minimum,
        'dot1d': lambda dtype: keras.layers.Dot(axes=1, dtype=dtype),
        'concatenate': lambda dtype: keras.layers.Concatenate(axis=axis, dtype=dtype),
    }[op](dtype='float64')


def _keras_backward(op, a, b, g, axis=-1):
    """The gradients of both inputs of a merge (the arrays have no batch axis), by TensorFlow in float64."""
    import tensorflow as tf

    layer = _keras_layer(op, axis)
    a_t, b_t = tf.constant(a[None]), tf.constant(b[None])
    with tf.GradientTape() as tape:
        tape.watch([a_t, b_t])
        y = layer([a_t, b_t])
    ga, gb = tape.gradient(y, [a_t, b_t], output_gradients=tf.constant(g.reshape(y.shape)))
    return ga.numpy().ravel(), gb.numpy().ravel()


def _program(tmp_path, op, a, b, g, config, out_type=WIDE, saved='ap_fixed<24,10>', stream=None):
    """The kernel on one sample; with ``stream`` (packet of the gradient, of a, of b) its stream twin too."""
    na, nb, ng = a.size, b.size, g.size
    kernel = 'concatenate' if op == 'concatenate' else op
    header = 'concatenate_backprop' if op == 'concatenate' else 'merge_backprop'
    reads = op in ('multiply', 'dot1d', 'maximum', 'minimum')
    saved_args = ', first, second' if reads else ''
    stream_part = ''
    if stream:
        stream_part = f"""
    typedef nnet::array<{WIDE}, {stream[0]}> grad_pkt_t;
    typedef nnet::array<{out_type}, {stream[1]}> a_pkt_t;
    typedef nnet::array<{out_type}, {stream[2]}> b_pkt_t;
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<a_pkt_t> a_stream("a");
    hls::stream<b_pkt_t> b_stream("b");
    {out_type} sa[{na}], sb[{nb}];
    autograd::array_to_stream<{ng}>(gy, grad_stream);
    nnet::{kernel}_backpass_stream<cfg>(grad_stream, a_stream, b_stream{saved_args});
    autograd::stream_to_array<{na}>(a_stream, sa);
    autograd::stream_to_array<{nb}>(b_stream, sb);"""
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/{header}.h"
{'#include "autograd/' + header + '_stream.h"' if stream else ''}
struct cfg {{
{config}
    typedef {WIDE} grad_t;
    typedef {WIDE} grad_accum_t;
}};
int main() {{
    double a_in[{na}] = {{{_values(a)}}};
    double b_in[{nb}] = {{{_values(b)}}};
    double g_in[{ng}] = {{{_values(g)}}};
    {saved} first[{na}], second[{nb}];
    cfg::grad_t gy[{ng}];
    {out_type} ga[{na}], gb[{nb}];
    for (int i = 0; i < {na}; i++) first[i] = a_in[i];
    for (int i = 0; i < {nb}; i++) second[i] = b_in[i];
    for (int i = 0; i < {ng}; i++) gy[i] = g_in[i];
    nnet::{kernel}_backpass<cfg>(gy, ga, gb{saved_args});{stream_part}
    for (int i = 0; i < {na}; i++) printf("%.17g %.17g\\n", (double)ga[i], {'(double)sa[i]' if stream else '0.0'});
    printf("--\\n");
    for (int i = 0; i < {nb}; i++) printf("%.17g %.17g\\n", (double)gb[i], {'(double)sb[i]' if stream else '0.0'});
}}
"""
    first, second = run_cpp(tmp_path, source).split('--')
    rows = lambda text: np.array([line.split() for line in text.split('\n') if line.strip()], dtype=float)  # noqa: E731
    return rows(first), rows(second)


ELEMENTWISE = 'static const unsigned n_elem = {n};'


@pytest.mark.parametrize('op', ['subtract', 'multiply', 'average'])
def test_an_elementwise_merge_equals_keras(tmp_path, op):
    rng = np.random.default_rng(1)
    a, b = np.round(rng.uniform(-3, 3, (2, 12)) * 256) / 256
    g = rng.uniform(-1, 1, 12)
    ga, gb = _program(tmp_path, op, a, b, g, ELEMENTWISE.format(n=12))
    want_a, want_b = _keras_backward(op, a, b, g)
    np.testing.assert_allclose(ga[:, 0], want_a, atol=QUANTUM)
    np.testing.assert_allclose(gb[:, 0], want_b, atol=QUANTUM)


def _with_ties(seed, n=12):
    rng = np.random.default_rng(seed)
    a, b = np.round(rng.uniform(-3, 3, (2, n)) * 256) / 256
    b[::3] = a[::3]  # every third element ties
    return a, b


@pytest.mark.parametrize('op', ['maximum', 'minimum'])
def test_maximum_and_minimum_equal_keras_and_a_tie_goes_to_the_first_input(tmp_path, op):
    a, b = _with_ties(4)
    g = np.random.default_rng(5).uniform(-1, 1, 12)
    ga, gb = _program(tmp_path, op, a, b, g, ELEMENTWISE.format(n=12))
    want_a, want_b = _keras_backward(op, a, b, g)
    np.testing.assert_allclose(ga[:, 0], want_a, atol=QUANTUM)
    np.testing.assert_allclose(gb[:, 0], want_b, atol=QUANTUM)
    ties = a == b
    np.testing.assert_allclose(ga[ties, 0], g[ties], atol=QUANTUM)  # the whole gradient to the first input
    assert (gb[ties, 0] == 0).all()
    chosen = (a > b) if op == 'maximum' else (a < b)
    np.testing.assert_allclose(gb[~ties & ~chosen, 0], g[~ties & ~chosen], atol=QUANTUM)
    assert (ga[~ties & ~chosen, 0] == 0).all()


def test_dot_equals_keras(tmp_path):
    rng = np.random.default_rng(2)
    a, b = np.round(rng.uniform(-2, 2, (2, 9)) * 256) / 256
    g = np.array([0.75])
    ga, gb = _program(tmp_path, 'dot1d', a, b, g, 'static const unsigned n_in = 9; static const unsigned n_out = 1;')
    want_a, want_b = _keras_backward('dot1d', a, b, g)
    np.testing.assert_allclose(ga[:, 0], want_a, atol=QUANTUM)
    np.testing.assert_allclose(gb[:, 0], want_b, atol=QUANTUM)


# shapes of the two inputs (without the batch axis) and Keras' axis (counted with it)
CONCAT = {
    'vector': ((5,), (3,), -1),
    'features': ((4, 3), (4, 2), 2),
    'features_last': ((4, 3), (4, 2), -1),
    'tokens': ((4, 3), (2, 3), 1),
    'cube_last': ((2, 3, 4), (2, 3, 1), 3),
    'cube_middle': ((2, 3, 4), (2, 2, 4), 2),
    'cube_first': ((2, 3, 4), (1, 3, 4), 1),
}


def concat_config(shape_a, shape_b, axis):
    """outer, inner and the lengths along the axis that the training config gives the kernel (hls4ml counts from 1)."""
    axis = (axis - 1 if axis > 0 else axis) % len(shape_a)
    return dict(
        cat_outer=int(np.prod(shape_a[:axis])),
        cat_inner=int(np.prod(shape_a[axis + 1 :])),
        cat_a=shape_a[axis],
        cat_b=shape_b[axis],
    )


@pytest.mark.parametrize('name', list(CONCAT))
def test_concatenate_equals_keras(tmp_path, name):
    shape_a, shape_b, axis = CONCAT[name]
    rng = np.random.default_rng(3)
    a, b = rng.uniform(-1, 1, shape_a), rng.uniform(-1, 1, shape_b)
    out_shape = list(shape_a)
    out_shape[(axis - 1 if axis > 0 else axis) % len(shape_a)] += shape_b[(axis - 1 if axis > 0 else axis) % len(shape_a)]
    g = rng.uniform(-1, 1, int(np.prod(out_shape)))
    config = ' '.join(f'static const int {key} = {value};' for key, value in concat_config(shape_a, shape_b, axis).items())
    ga, gb = _program(tmp_path, 'concatenate', a, b, g, config)
    want_a, want_b = _keras_backward('concatenate', a, b, g.reshape(out_shape), axis)
    np.testing.assert_allclose(ga[:, 0], want_a, atol=QUANTUM)
    np.testing.assert_allclose(gb[:, 0], want_b, atol=QUANTUM)


def test_the_gradient_is_converted_to_the_type_of_the_input_it_goes_to(tmp_path):
    narrow = 'ap_fixed<8,3,AP_RND,AP_SAT>'  # +-4
    a, b = np.array([2.0, -3.0]), np.array([1.5, 4.0])
    ga, gb = _program(tmp_path, 'multiply', a, b, np.array([6.0, -6.0]), ELEMENTWISE.format(n=2), out_type=narrow)
    np.testing.assert_allclose(ga[:, 0], [4.0 - 2**-5, -4.0], atol=1e-12)  # 9 and -24, saturated
    np.testing.assert_allclose(gb[:, 0], [4.0 - 2**-5, 4.0 - 2**-5], atol=1e-12)  # 12 and 18
    ga, gb = _program(tmp_path, 'subtract', a, b, np.array([-4.0, 4.0]), ELEMENTWISE.format(n=2), out_type=narrow)
    np.testing.assert_allclose(gb[:, 0], [4.0 - 2**-5, -4.0], atol=1e-12)  # -g: +4 saturates


def _model(op, with_dot=False):
    inp = keras.Input((6,), name='x')
    a = keras.layers.Dense(5, name='a')(inp)
    b = keras.layers.Dense(3 if op == 'concatenate' else 5, name='b')(inp)
    merged = _layer(op)([a, b])
    return keras.Model(inp, keras.layers.Dense(2, name='out')(merged))


def _layer(op):
    return {
        'subtract': keras.layers.Subtract,
        'multiply': keras.layers.Multiply,
        'average': keras.layers.Average,
        'maximum': keras.layers.Maximum,
        'minimum': keras.layers.Minimum,
        'dot1d': lambda name: keras.layers.Dot(axes=1, name=name),
        'concatenate': lambda name: keras.layers.Concatenate(name=name),
    }[op](name='merge')


def _tied_model(op):
    """Two branches that agree on the first two units for every input (kernel and bias equal): two elements of five tie."""
    model = _model(op)
    a, b = model.get_layer('a'), model.get_layer('b')
    (ka, ba), (kb, bb) = a.get_weights(), b.get_weights()
    kb[:, :2], bb[:2] = ka[:, :2], ba[:2]
    b.set_weights([kb, bb])
    return model


def _tokens_model(axis):
    inp = keras.Input((4, 3), name='x')
    a = keras.layers.Dense(2, name='a')(inp)
    b = keras.layers.Dense(2 if axis == 1 else 3, name='b')(inp)
    merged = keras.layers.Concatenate(axis=axis, name='merge')([a, b])
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(merged)))


MODELS = {
    'subtract': (lambda: _model('subtract'), 6),
    'multiply': (lambda: _model('multiply'), 6),
    'average': (lambda: _model('average'), 6),
    'maximum': (lambda: _tied_model('maximum'), 6),
    'minimum': (lambda: _tied_model('minimum'), 6),
    'dot1d': (lambda: _model('dot1d'), 6),
    'concatenate': (lambda: _model('concatenate'), 6),
    'concatenate_features': (lambda: _tokens_model(2), 12),
    'concatenate_tokens': (lambda: _tokens_model(1), 12),
}


def data(features):
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, features)) * 256) / 256
    return x, np.tanh(x @ (rng.uniform(-1, 1, (features, 2)) * 0.2))


@pytest.mark.parametrize('name', list(MODELS))
def test_a_merge_is_in_the_plan_and_both_branches_are_trained(tmp_path, name):
    build, _ = MODELS[name]
    model = build()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    kinds = {step.layer.name: step.kind.name for step in plan}
    assert kinds['merge'] == ('dot1d' if name == 'dot1d' else name.split('_')[0])
    assert {'a', 'b', 'out'} <= set(kinds)  # the gradient reaches both branches


@pytest.mark.parametrize('name', list(MODELS))
def test_a_model_with_a_merge_trains_like_keras(tmp_path, name):
    compiler()
    build, features = MODELS[name]
    keras.utils.set_random_seed(0)
    x, y = data(features)
    bench = Bench(tmp_path, build(), x, y, {'name': 'SGD', 'learning_rate': 2**-5}, batch_size=4)
    result = bench.check(name, tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['a/kernel']['update'] > 1e-3 and result['tensors']['b/kernel']['update'] > 1e-3
