"""ADD-BWD-P: Add sends its gradient to every input; where a tensor has several consumers the gradients are summed."""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _firmware(tmp_path, g, types=(WIDE, WIDE), second=True):
    n = len(g)
    values = ', '.join(repr(float(v)) for v in g)
    second_decl, second_arg = (f'{types[1]} b[{n}];', 'b') if second else ('', '(char *)0')
    print_b = f'for (int i = 0; i < {n}; i++) printf("%.17g ", (double)b[i]); printf("\\n");' if second else ''
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/add_backprop.h"
struct cfg {{
    static const unsigned n_elem = {n};
    typedef {WIDE} grad_t;
}};
int main() {{
    double g_in[{n}] = {{{values}}};
    cfg::grad_t gy[{n}];
    {types[0]} a[{n}];
    {second_decl}
    for (int i = 0; i < {n}; i++) gy[i] = g_in[i];
    nnet::add_backpass<cfg>(gy, a, {second_arg});
    for (int i = 0; i < {n}; i++) printf("%.17g ", (double)a[i]);
    printf("\\n");
    {print_b}
}}
"""
    lines = run_cpp(tmp_path, source).splitlines()
    return [np.array(line.split(), dtype=float) for line in lines]


def test_the_gradient_goes_unchanged_to_both_inputs(tmp_path):
    g = np.random.default_rng(0).uniform(-1, 1, 12)
    first, second = _firmware(tmp_path, g)
    quantized = np.round(g * 2**32) / 2**32
    np.testing.assert_allclose(first, quantized, atol=0)
    np.testing.assert_allclose(second, quantized, atol=0)


def test_each_input_takes_the_gradient_in_its_own_type(tmp_path):
    first, second = _firmware(
        tmp_path, np.array([6.0, -6.0, 0.5]), types=('ap_fixed<8,3,AP_RND,AP_SAT>', 'ap_fixed<24,10,AP_RND,AP_SAT>')
    )
    np.testing.assert_allclose(first, [4.0 - 2**-5, -4.0, 0.5], atol=1e-12)  # saturates in the narrow type
    np.testing.assert_allclose(second, [6.0, -6.0, 0.5], atol=1e-12)


def test_an_input_that_needs_no_gradient_is_skipped(tmp_path):
    (first,) = _firmware(tmp_path, np.array([0.25, -0.5]), second=False)
    np.testing.assert_allclose(first, [0.25, -0.5], atol=1e-12)


def _residual():
    inp = keras.Input((4,), name='x')
    a = keras.layers.Dense(6, activation='relu', name='a')(inp)
    b = keras.layers.Dense(6, activation='relu', name='b')(a)
    c = keras.layers.Dense(6, name='c')(b)
    summed = keras.layers.Add(name='add')([a, c])  # the skip leaves the network in the middle
    return keras.Model(inp, keras.layers.Dense(2, name='out')(summed))


def test_a_residual_block_is_in_the_plan_with_the_skip_branching_off_the_middle(tmp_path):
    model = _residual()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plan = plan_backward(convert(model, config, tmp_path / 'prj'))
    assert [(step.layer.name, step.kind.name) for step in plan] == [
        ('out', 'dense'), ('add', 'add'), ('c', 'dense'), ('b_relu', 'relu'),
        ('b', 'dense'), ('a_relu', 'relu'), ('a', 'dense'),
    ]  # fmt: skip


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    return Bench(tmp_path_factory.mktemp('add'), _residual(), x, y, {'name': 'SGD', 'learning_rate': 0.05}, batch_size=4)


def test_a_residual_network_trains_like_keras(bench):
    result = bench.check('residual', tier='wide', epochs=6, seed=1)
    assert result['passed'], result['tensors']
    assert {'a/kernel', 'b/kernel', 'c/kernel', 'out/kernel'} <= set(result['tensors'])  # the skip and the branch both train
    # the gradient of a is the sum of what the skip and the branch send down: a/kernel moves differently from a plain chain
    assert 'add_backpass' in (bench.project / 'firmware' / 'training' / 'trainable_top.h').read_text()
