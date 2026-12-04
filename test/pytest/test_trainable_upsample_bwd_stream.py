"""UPSAMPLE-BWD-S: the upsampling backward kernel on streams, equal to the array kernel bit for bit and to Keras.

(The stream kernel of this row was contributed separately; the twin here is the adapter of the other rows.)"""

import keras
import numpy as np
import pytest
from test_trainable_upsample_bwd import QUANTUM, WIDE, _keras_backward, _model, _values
from trainable_harness import Bench
from trainable_utils import run_cpp


def _both(tmp_path, height, width, channels, factors, g, grad_packet, in_packet):
    new_height, new_width = height * factors[0], width * factors[1]
    n_in, n_out = height * width * channels, new_height * new_width * channels
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_types.h"
#include "autograd/upsample_backprop.h"
#include "autograd/upsample_backprop_stream.h"
struct cfg {{
    static const unsigned height = {height};
    static const unsigned width = {width};
    static const unsigned n_chan = {channels};
    static const unsigned new_height = {new_height};
    static const unsigned new_width = {new_width};
    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
    typedef {WIDE} grad_accum_t;
}};
typedef nnet::array<{WIDE}, {grad_packet}> grad_pkt_t;
typedef nnet::array<{WIDE}, {in_packet}> in_pkt_t;
int main() {{
    double g_in[{n_out}] = {{{_values(g)}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gxa[{n_in}], gxb[{n_in}];
    for (int i = 0; i < {n_out}; i++) gy[i] = g_in[i];
    nnet::upsample_backpass<cfg>(gy, gxa);
    hls::stream<grad_pkt_t> grad_stream("grad");
    hls::stream<in_pkt_t> out_stream("out");
    autograd::array_to_stream<{n_out}>(gy, grad_stream);
    nnet::upsample_backpass_stream<cfg>(grad_stream, out_stream);
    autograd::stream_to_array<{n_in}>(out_stream, gxb);
    for (int i = 0; i < {n_in}; i++) printf("%.17g %.17g\\n", (double)gxa[i], (double)gxb[i]);
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float)


@pytest.mark.parametrize('grad_packet,in_packet', [(2, 2), (1, 1), (4, 2)])
def test_the_stream_twin_equals_the_array_kernel_and_keras(tmp_path, grad_packet, in_packet):
    height, width, channels, size = 3, 2, 2, (2, 3)  # 6 x 6 x 2 = 72 values out, 12 in
    g = np.random.default_rng(5).uniform(-1, 1, height * size[0] * width * size[1] * channels)
    both = _both(tmp_path, height, width, channels, size, g, grad_packet, in_packet)
    assert (both[:, 0] == both[:, 1]).all()
    layer = keras.layers.UpSampling2D(size, dtype='float64')
    np.testing.assert_allclose(both[:, 1], _keras_backward(layer, (height, width, channels), g), atol=QUANTUM)


@pytest.mark.parametrize(
    'layer,shape',
    [(keras.layers.UpSampling2D((2, 3), name='up'), (4, 5, 2)), (keras.layers.UpSampling1D(2, name='up'), (6, 2))],
    ids=['2d', '1d'],
)
def test_a_network_with_upsampling_trains_like_keras_in_io_stream(tmp_path, layer, shape):
    keras.utils.set_random_seed(0)
    model = _model(layer, shape)
    n = int(np.prod(shape))
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (8, n)) * 256) / 256
    y = np.tanh(x @ (rng.uniform(-1, 1, (n, 2)) * 0.2))
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-6}, batch_size=4, io_type='io_stream')
    result = bench.check('upsample_stream', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert {'first/kernel', 'out/kernel'} <= set(result['tensors'])
