"""POOL1D-BWD-S: the 1D pooling backward kernels on streams of packets, equal to the array kernels and to Keras."""

import filecmp

import keras
import numpy as np
import pytest
from test_trainable_pool1d_bwd import QUANTUM, WIDE, _cnn, _fields, _geometry, _keras_backward, _sample, data
from trainable_harness import Bench
from trainable_utils import compiler, convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward


def _both(tmp_path, kind, geometry, x, g, grad_packet, in_packet):
    n_in, n_out = geometry['n_in'] * geometry['n_filt'], geometry['n_out'] * geometry['n_filt']
    values = lambda array: ', '.join(repr(float(v)) for v in np.ravel(array))  # noqa: E731
    if kind == 'max':
        array_call, stream_call = 'maxpool1d_backpass<cfg>(gy, gxa, data)', 'maxpool1d_backpass_stream<cfg>(a, b, data)'
    else:
        array_call, stream_call = 'avgpool1d_backpass<cfg>(gy, gxa)', 'avgpool1d_backpass_stream<cfg>(a, b)'
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/{kind}pool1d_backprop.h"
#include "autograd/stream_adapter.h"
#include "autograd/{kind}pool1d_backprop_stream.h"
struct cfg {{
{_fields(geometry)}    static const bool count_pad = false;
    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double x_in[{n_in}] = {{{values(x)}}};
    double g_in[{n_out}] = {{{values(g)}}};
    ap_fixed<24, 12> data[{n_in}];
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int i = 0; i < {n_in}; i++) data[i] = x_in[i];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::{array_call};
    hls::stream<grad_pkt_t> a("grad");
    hls::stream<in_pkt_t> b("out");
    autograd::array_to_stream<{n_out}>(gy, a);
    nnet::{stream_call};
    autograd::stream_to_array<{n_in}>(b, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('kind', ['max', 'avg'])
@pytest.mark.parametrize('grad_packet,in_packet', [(2, 2), (1, 1), (10, 20)])
def test_the_stream_twin_equals_the_array_kernel_bit_for_bit_and_keras(tmp_path, kind, grad_packet, in_packet):
    geometry = _geometry()
    x, g = _sample(3, geometry)
    both = _both(tmp_path, kind, geometry, x, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(kind, geometry, x, g), atol=QUANTUM)


@pytest.mark.parametrize('kind', ['max', 'avg'])
def test_overlapping_windows_and_padding_on_streams(tmp_path, kind):
    geometry = _geometry(n_in=10, pool=3, stride=2, padding='same')
    x, g = _sample(4, geometry)
    both = _both(tmp_path, kind, geometry, x, g, geometry['n_filt'], geometry['n_filt'])
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], _keras_backward(kind, geometry, x, g, 'same'), atol=8 * QUANTUM)


# hls4ml's stream kernels of 1D pooling do not take padding: the models are overlapping windows over a valid input
STREAM_MODELS = {
    'max_overlapping': dict(kind='max', pool=3, strides=2, length=11),
    'avg_overlapping': dict(kind='avg', pool=3, strides=2, length=11),
}


@pytest.fixture(scope='module', params=list(STREAM_MODELS))
def benches(request, tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)
    spec = STREAM_MODELS[request.param]
    x, y = data(spec['length'])
    model = _cnn(**spec)
    root = tmp_path_factory.mktemp(request.param)
    return {
        io_type: Bench(root / io_type, model, x, y, {'name': 'SGD', 'learning_rate': 0.02}, batch_size=4, io_type=io_type)
        for io_type in ('io_parallel', 'io_stream')
    }


def test_a_cnn_with_1d_pooling_trains_in_io_stream_bit_for_bit_like_io_parallel(benches):
    out = {io_type: bench.run('equal', epochs=4, seed=3)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    assert filecmp.cmp(out['io_parallel'] / 'loss.txt', out['io_stream'] / 'loss.txt', shallow=False)


def test_a_cnn_with_1d_pooling_trains_in_io_stream_like_keras(benches):
    result = benches['io_stream'].check('keras', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']


@pytest.mark.parametrize('kind', ['max', 'avg'])
def test_padding_in_io_stream_is_refused_before_a_file_is_written(tmp_path, kind):
    # upstream's stream kernel of 1D pooling asserts that there is no padding: the forward pass would stop
    model = _cnn(kind, pool=3, strides=2, padding='same', length=11)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj', io_type='io_stream')
    with pytest.raises(BackwardSupportError, match="padding='valid'"):
        plan_backward(hls_model)
    with pytest.raises(BackwardSupportError, match="padding='valid'"):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()
    plan_backward(convert(model, config, tmp_path / 'parallel'))  # io_parallel takes it
