"""BN-BWD-S: the BatchNormalization backward kernel on streams, equal to the array kernel bit for bit."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_bn_bwd import WIDE, _cnn, _data, _keras_batches, _values
from trainable_harness import Bench
from trainable_references import fold_batch_normalization
from trainable_utils import compiler, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.optimizer_types import derive_scalar_type

LR = 0.0625


def _run(tmp_path, n_channels, n_pixels, scale, bias, batches, packet=None, needs_input_grad=True, trained=True):
    """Run the array kernel (cfgA) and the stream twin (cfgB) on the same samples.

    Returns the pairs (array, stream) of the gradients for the layer below (none without them), the scale and the bias."""
    n = n_channels * n_pixels
    packet = packet or n_channels
    size = len(batches[0][0])
    params = tcfg.normalize_optimizer({'name': 'SGD', 'learning_rate': LR})
    params.pop('name')
    scalar = derive_scalar_type(tcfg.OptimizerConfig('SGD', params))
    n_filt = n_channels if n_pixels > 1 else -1  # hls4ml: n_filt is -1 for a normalization after a Dense layer
    array_out = 'gxa' if needs_input_grad else '(char *)0'
    stream_out = 'in_stream' if needs_input_grad else 'no_gradient'
    read_back = (
        f'      autograd::stream_to_array<{n}>(in_stream, gxb);\n'
        f'      for (int i = 0; i < {n}; i++) printf("g %.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);\n'
        if needs_input_grad
        else ''
    )
    calls = []
    for x, g in batches:
        for s in range(size):
            update = 'true' if s == size - 1 else 'false'
            calls.append(
                f'    {{ double x_in[{n}] = {{{_values(x[s])}}}; double g_in[{n}] = {{{_values(g[s])}}};\n'
                f'      for (int i = 0; i < {n}; i++) {{ x[i] = x_in[i]; gy[i] = g_in[i]; }}\n'
                f'      nnet::batchnorm_backpass<cfgA>(gy, {array_out}, x, sa, ba, {update}, hyper);\n'
                f'      autograd::array_to_stream<{n}>(gy, grad_stream);\n'
                f'      nnet::batchnorm_backpass_stream<cfgB>(grad_stream, {stream_out}, x, sb, bb, {update}, hyper);\n'
                f'{read_back}    }}'
            )
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"
#include "autograd/sgd.h"
#include "autograd/batchnorm_backprop.h"
#include "autograd/stream_adapter.h"
#include "autograd/batchnorm_backprop_stream.h"
typedef {scalar.cpp} opt_scalar_t;
struct base {{
    static const unsigned n_in = {n};
    static const unsigned n_filt = {n_filt};
    static const unsigned n_scale_bias = {n_channels};
    static const int n_weights = n_scale_bias;
    static const int n_bias = n_scale_bias;
    static const int n_rows = n_scale_bias;
    static const bool trained = {str(trained).lower()};
    static const bool needs_input_grad = {str(needs_input_grad).lower()};
    static const unsigned batch_size = {size};
    static const unsigned batch_log2 = {int(np.log2(size))};
    typedef {WIDE} scale_t;
    typedef {WIDE} bias_t;
    typedef {WIDE} grad_t;
    {f'typedef {WIDE} in_grad_t;' if needs_input_grad else ''}
    typedef {WIDE} grad_accum_t;
    typedef {WIDE} opt_m_t;
    typedef {WIDE} opt_v_t;
    typedef autograd::Sgd rule_t;
}};
struct cfgA : base {{}};  // two types, so that the two kernels keep separate state
struct cfgB : base {{}};
typedef nnet::array<{WIDE}, {packet}> pkt_t;
int main() {{
    double s_in[{n_channels}] = {{{_values(scale)}}};
    double b_in[{n_channels}] = {{{_values(bias)}}};
    cfgA::scale_t sa[{n_channels}], sb[{n_channels}];
    cfgA::bias_t ba[{n_channels}], bb[{n_channels}];
    for (int c = 0; c < {n_channels}; c++) {{ sa[c] = sb[c] = s_in[c]; ba[c] = bb[c] = b_in[c]; }}
    ap_fixed<24, 12> x[{n}];
    cfgA::grad_t gy[{n}];
    {'cfgA::in_grad_t gxa[%d], gxb[%d];' % (n, n) if needs_input_grad else ''}
    hls::stream<pkt_t> grad_stream("grad_stream");
    hls::stream<pkt_t> in_stream("in_stream");
    autograd::NullStream no_gradient;
    autograd::Hyper<opt_scalar_t> hyper;
    hyper.learning_rate = {LR!r}; hyper.beta_1 = 0; hyper.beta_2 = 0; hyper.epsilon = 0;
{chr(10).join(calls)}
    for (int c = 0; c < {n_channels}; c++) printf("s %.17g %.17g\\n", (double)sa[c], (double)sb[c]);
    for (int c = 0; c < {n_channels}; c++) printf("b %.17g %.17g\\n", (double)ba[c], (double)bb[c]);
}}
"""
    pairs = {'g': [], 's': [], 'b': []}
    for line in run_cpp(tmp_path, source).splitlines():
        kind, a, b = line.split()
        pairs[kind].append((a, b))
    return pairs


def _identical(pairs):
    return all(a == b for items in pairs.values() for a, b in items)  # the text of %.17g: equal doubles, equal text


@pytest.mark.parametrize('packet', [12, 1, 3, 6])
def test_the_stream_twin_equals_the_array_kernel_bit_for_bit(tmp_path, packet):
    scale, bias, batches = _data(0, 3, 4, 2, 4)
    pairs = _run(tmp_path, 3, 4, scale, bias, batches, packet=packet)
    assert len(pairs['g']) == 8 * 12 and _identical(pairs)


def test_the_twin_equals_keras(tmp_path):
    scale, bias, batches = _data(1, 3, 4, 2, 2)
    pairs = _run(tmp_path, 3, 4, scale, bias, batches)
    want_dx, want_s, want_b = _keras_batches(3, 4, scale, bias, batches)
    np.testing.assert_allclose(np.array(pairs['g'], dtype=float)[:, 1].reshape(-1, 12), want_dx, atol=1e-6)
    np.testing.assert_allclose(np.array(pairs['s'], dtype=float)[:, 1], want_s, atol=1e-6)
    np.testing.assert_allclose(np.array(pairs['b'], dtype=float)[:, 1], want_b, atol=1e-6)


def test_after_a_dense_layer_without_a_gradient_below_and_frozen(tmp_path):
    scale, bias, batches = _data(2, 4, 1, 1, 2)  # one channel per element
    pairs = _run(tmp_path, 4, 1, scale, bias, batches, needs_input_grad=False)
    assert pairs['g'] == [] and _identical(pairs)
    _, want_s, _ = _keras_batches(4, 1, scale, bias, batches)
    np.testing.assert_allclose(np.array(pairs['s'], dtype=float)[:, 1], want_s, atol=1e-6)
    frozen = _run(tmp_path, 4, 1, scale, bias, batches, trained=False)
    assert _identical(frozen)
    np.testing.assert_allclose(np.array(frozen['s'], dtype=float)[:, 1], scale, atol=1e-9)


@pytest.fixture(scope='module')
def benches(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    model = _cnn()
    reference = fold_batch_normalization(model, seed=1)
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, 6 * 6 * 2)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (6 * 6 * 2, 2)) * 0.2))
    root = tmp_path_factory.mktemp('bn_stream')
    return {
        io_type: Bench(
            root / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': 0.03},
            batch_size=4,
            io_type=io_type,
            reference=reference,
        )
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_cnn_with_batch_normalization_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_cnn_with_batch_normalization_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'conv/kernel', 'bn/kernel', 'bn/bias', 'out/kernel'} <= set(result['tensors'])
    top = (benches['io_stream'].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'batchnorm_backpass_stream' in top
