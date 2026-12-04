"""RELU6-BWD-S: the ReLU6 backward kernel on streams, equal to the array kernel bit for bit and to Keras.

No project with relu6 can be built in io_stream: hls4ml's Vivado backend has no stream version of the forward kernel, so the
plugin refuses such a project (the twin is tested on its own, as a kernel).
"""

import numpy as np
import pytest
from test_trainable_relu6_bwd import _keras_relu6_backward, _model
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _run(tmp_path, pre, g, grad_packet, in_packet, in_grad_t=WIDE):
    n = len(pre)
    values = lambda array: ', '.join(repr(float(v)) for v in array)  # noqa: E731
    src = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/relu6_backprop.h"
#include "autograd/relu6_backprop_stream.h"
struct cfg {{
    static const unsigned n_in = {n};
    typedef {WIDE} grad_t;
    typedef {in_grad_t} in_grad_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{in_grad_t}, {in_packet}> in_pkt_t;
int main() {{
    double pre_in[{n}] = {{{values(pre)}}};
    double g_in[{n}] = {{{values(g)}}};
    ap_fixed<24, 10> pre[{n}];
    cfg::grad_t gy[{n}];
    cfg::in_grad_t gx[{n}], gs[{n}];
    for (int i = 0; i < {n}; i++) {{ pre[i] = pre_in[i]; gy[i] = g_in[i]; }}
    nnet::relu6_backpass<cfg>(gy, gx, pre);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n}>(gy, grad_stream);
    nnet::relu6_backpass_stream<cfg>(grad_stream, out_stream, pre);
    autograd::stream_to_array<{n}>(out_stream, gs);
    for (int i = 0; i < {n}; i++) printf("%.17g %.17g\\n", (double)gx[i], (double)gs[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, src).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(12, 12), (4, 3), (1, 1), (6, 2)])
def test_the_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    rng = np.random.default_rng(grad_packet)
    pre = np.round(rng.uniform(-2, 8, 12) * 1024) / 1024
    pre[3], pre[5] = 0.0, 6.0  # the corners: Keras' derivative is 0 at both
    g = rng.uniform(-1, 1, 12)
    both = _run(tmp_path, pre, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()  # the same doubles, bit for bit
    np.testing.assert_allclose(both[:, 1], _keras_relu6_backward(pre, g), atol=1e-9)


def test_the_twin_converts_to_the_type_of_the_layer_below(tmp_path):
    pre, g = np.array([1.0, -1.0, 7.0, 0.5]), np.array([6.0, 6.0, 6.0, 0.25])
    both = _run(tmp_path, pre, g, 2, 4, in_grad_t='ap_fixed<8,3,AP_RND,AP_SAT>')
    assert (both[:, 0] == both[:, 1]).all()
    np.testing.assert_allclose(both[:, 1], [4.0 - 2**-5, 0.0, 0.0, 0.25], atol=1e-12)


def test_a_project_with_relu6_in_io_stream_is_refused_before_a_file_is_written(tmp_path):
    # upstream's Vivado backend has no stream version of its relu6 forward kernel: the project would not compile
    model = _model()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj', io_type='io_stream')
    with pytest.raises(BackwardSupportError, match='io_stream forward kernel'):
        plan_backward(hls_model)
    with pytest.raises(BackwardSupportError, match='io_stream forward kernel'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()
