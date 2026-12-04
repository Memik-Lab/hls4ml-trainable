"""ADD-BWD-S: Add on streams, with upstream's Clone layer for a tensor that feeds two layers; equals io_parallel."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_add_bwd import WIDE, _residual
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward


def _both(tmp_path, g, in_types, packets, second=True):
    n = len(g)
    values = ', '.join(repr(float(v)) for v in g)
    arrays = f'{in_types[0]} a[{n}], sa[{n}];' + (f' {in_types[1]} b[{n}], sb[{n}];' if second else '')
    stream_second = 'second_stream' if second else 'no_gradient'
    array_second = 'b' if second else '(char *)0'
    read_second = f'autograd::stream_to_array<{n}>(second_stream, sb);' if second else ''
    print_second = (
        f'for (int i = 0; i < {n}; i++) printf("b %.17g %.17g\\n", (double)b[i], (double)sb[i]);' if second else ''
    )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/add_backprop.h"
#include "autograd/stream_adapter.h"
#include "autograd/add_backprop_stream.h"
struct cfg {{
    static const unsigned n_elem = {n};
    typedef {WIDE} grad_t;
}};
typedef nnet::array<{WIDE}, {packets[0]}> grad_pkt_t;
typedef nnet::array<{in_types[0]}, {packets[1]}> first_pkt_t;
typedef nnet::array<{in_types[1]}, {packets[2]}> second_pkt_t;
int main() {{
    double g_in[{n}] = {{{values}}};
    cfg::grad_t gy[{n}];
    {arrays}
    for (int i = 0; i < {n}; i++) gy[i] = g_in[i];
    nnet::add_backpass<cfg>(gy, a, {array_second});
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<first_pkt_t> first_stream("first");
    hls::stream<second_pkt_t> second_stream("second");
    autograd::NullStream no_gradient;
    autograd::array_to_stream<{n}>(gy, grad_stream);
    nnet::add_backpass_stream<cfg>(grad_stream, first_stream, {stream_second});
    autograd::stream_to_array<{n}>(first_stream, sa);
    {read_second}
    for (int i = 0; i < {n}; i++) printf("a %.17g %.17g\\n", (double)a[i], (double)sa[i]);
    {print_second}
}}
"""
    rows = [line.split() for line in run_cpp(tmp_path, source).splitlines()]
    return {kind: np.array([[float(a), float(b)] for k, a, b in rows if k == kind]) for kind in ('a', 'b')}


@pytest.mark.parametrize('packets', [(12, 12, 12), (1, 1, 1), (4, 3, 6)])
def test_the_stream_twin_equals_the_array_kernel(tmp_path, packets):
    g = np.random.default_rng(1).uniform(-1, 1, 12)
    narrow, wide = 'ap_fixed<8,3,AP_RND,AP_SAT>', 'ap_fixed<24,10,AP_RND,AP_SAT>'
    both = _both(tmp_path, g * 4, (narrow, wide), packets)
    for kind in ('a', 'b'):
        assert (both[kind][:, 0] == both[kind][:, 1]).all()
    assert np.abs(both['a'][:, 1]).max() <= 4  # the narrow input saturates, the wide one carries the gradient
    np.testing.assert_allclose(both['b'][:, 1], np.round(g * 4 * 2**14) / 2**14, atol=2**-13)


def test_an_input_that_needs_no_gradient_is_skipped_on_streams(tmp_path):
    g = np.random.default_rng(2).uniform(-1, 1, 6)
    both = _both(tmp_path, g, (WIDE, WIDE), (6, 6, 6), second=False)
    assert (both['a'][:, 0] == both['a'][:, 1]).all() and both['b'].size == 0


def test_the_clone_of_upstreams_stream_projects_is_not_a_step_of_the_plan(tmp_path):
    model = _residual()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    plans = {}
    for io_type in ('io_parallel', 'io_stream'):
        plans[io_type] = [
            step.layer.name for step in plan_backward(convert(model, config, tmp_path / io_type, io_type=io_type))
        ]
    assert (
        plans['io_stream'] == plans['io_parallel']
    )  # the Clone passes the gradient through; the walk sums the two branches


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    model = _residual()
    root = tmp_path_factory.mktemp('add_stream')
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 0.05}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_residual_network_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=5, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_residual_network_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=6, seed=1)
    assert result['passed'], result['tensors']
    assert {'a/kernel', 'b/kernel', 'c/kernel', 'out/kernel'} <= set(result['tensors'])
    top = (benches['io_stream'].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'nnet::clone_stream' in top and 'add_backpass_stream' in top
