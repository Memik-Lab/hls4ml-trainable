"""LN-FWD-P: LayerNormalization forward of the training firmware (io_parallel), against Keras.

hls4ml's own kernel (``nnet::layernormalize``) is a table for 1/sqrt and io_parallel only; the training firmware uses the
forward of the plugin (nnet_utils/nnet_layernorm_train.h): the exact integer square root and reciprocal, so that the
forward and the backward (which recomputes the statistics with the same code) agree to the last bit. The Keras layer is the
oracle: x over the features of each token, population variance, epsilon exact (the converter keeps it as given), gamma and
beta. The training project replaces the layer's config and call in a trainable model only.
"""

import keras
import numpy as np
import pytest
from trainable_utils import convert, run_cpp

from hls4ml.trainable import config as tcfg

WIDE = 'ap_fixed<48,16,AP_RND,AP_SAT>'


def _values(array):
    return ', '.join(repr(float(v)) for v in np.ravel(array))


def _keras_forward(x, gamma, beta, epsilon):
    layer = keras.layers.LayerNormalization(epsilon=epsilon, dtype='float64')
    layer.build(x.shape)
    layer.set_weights([gamma, beta])
    return np.asarray(layer(x))


def _firmware_forward(tmp_path, x, gamma, beta, epsilon, accum_t=WIDE, x_t='ap_fixed<24,10>', y_t=WIDE):
    batch, tokens, features = x.shape
    n = tokens * features
    rows = ',\n'.join('{' + _values(sample) + '}' for sample in x)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_layernorm_train.h"
struct cfg : nnet::layernormalization_config {{
    static const unsigned seq_len = {tokens};
    static const unsigned n_in = {features};
    static constexpr double epsilon = {epsilon!r};
    typedef {WIDE} scale_t;
    typedef {WIDE} bias_t;
    typedef {accum_t} accum_t;
    typedef {accum_t} xhat_t;
    typedef {accum_t} inv_t;
}};
int main() {{
    double x_in[{batch}][{n}] = {{{rows}}};
    double g_in[{features}] = {{{_values(gamma)}}};
    double b_in[{features}] = {{{_values(beta)}}};
    cfg::scale_t scale[{features}];
    cfg::bias_t bias[{features}];
    for (int i = 0; i < {features}; i++) {{ scale[i] = g_in[i]; bias[i] = b_in[i]; }}
    for (int s = 0; s < {batch}; s++) {{
        {x_t} x[{n}];
        {y_t} y[{n}];
        for (int i = 0; i < {n}; i++) x[i] = x_in[s][i];
        nnet::layernormalization<{x_t}, {y_t}, cfg>(x, y, scale, bias);
        for (int i = 0; i < {n}; i++) printf("%.17g ", (double)y[i]);
        printf("\\n");
    }}
}}
"""
    return np.array([line.split() for line in run_cpp(tmp_path, source).splitlines()], dtype=float).reshape(x.shape)


def _inputs(seed, shape):
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(-3, 3, shape) * 1024) / 1024
    features = shape[-1]
    return x, rng.uniform(0.5, 1.5, features), rng.uniform(-0.5, 0.5, features)


@pytest.mark.parametrize(
    'shape,epsilon',
    [((3, 6, 8), 1e-3), ((2, 4, 6), 1e-5), ((2, 5, 5), 2e-3), ((2, 1, 16), 1e-3), ((2, 7, 3), 1e-6)],
    ids=['T6_D8', 'T4_D6_eps1e-5', 'T5_D5_eps2e-3', 'one_token', 'T7_D3_eps1e-6'],
)
def test_the_forward_matches_keras(tmp_path, shape, epsilon):
    x, gamma, beta = _inputs(shape[1], shape)
    got = _firmware_forward(tmp_path, x, gamma, beta, epsilon)
    np.testing.assert_allclose(got, _keras_forward(x, gamma, beta, epsilon), atol=1e-6)


def test_a_constant_token_gives_beta(tmp_path):
    # variance 0: the output is beta (x - mu is zero), the epsilon keeps the square root away from 0
    x = np.full((1, 2, 4), 0.75)
    gamma, beta = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.5, -0.5, 0.25, 0.0])
    got = _firmware_forward(tmp_path, x, gamma, beta, 1e-3)
    np.testing.assert_allclose(got[0, 0], beta, atol=1e-9)


def test_a_narrow_accumulator_stays_close_to_keras(tmp_path):
    x, gamma, beta = _inputs(2, (2, 4, 8))
    narrow = 'ap_fixed<24,8,AP_RND,AP_SAT>'
    got = _firmware_forward(tmp_path, x, gamma, beta, 1e-3, accum_t=narrow)
    np.testing.assert_allclose(got, _keras_forward(x, gamma, beta, 1e-3), atol=2e-3)


def _model(epsilon=1e-3):
    inp = keras.Input((6, 8), name='x')
    h = keras.layers.Dense(8, name='first')(inp)
    h = keras.layers.LayerNormalization(epsilon=epsilon, name='ln')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def test_a_trainable_project_calls_the_training_forward_and_a_plain_one_is_upstreams(tmp_path):
    from hls4ml.utils import config_from_keras_model

    model = _model(epsilon=2e-3)
    trained = convert(model, tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2), tmp_path / 't')
    layer = next(layer for layer in trained.get_layers() if layer.name == 'ln')
    assert 'nnet::layernormalization<' in layer.get_attr('function_cpp')
    assert 'nnet_utils/nnet_layernorm_train.h' in layer.get_attr('include_header')
    assert 'static const unsigned n_in = 8;' in layer.get_attr('config_cpp')  # the features: the tokens are seq_len
    assert 'static const unsigned seq_len = 6;' in layer.get_attr('config_cpp')
    assert 'epsilon = 0.002' in layer.get_attr('config_cpp')  # the epsilon as given, not rounded to a power of ten
    plain = convert(model, config_from_keras_model(model, granularity='name'), tmp_path / 'p')
    layer = next(layer for layer in plain.get_layers() if layer.name == 'ln')
    assert 'nnet::layernormalize<' in layer.get_attr('function_cpp')  # upstream's, with its inverse-square-root table
    assert 'nnet_layernorm_train.h' not in ' '.join(layer.get_attr('include_header'))
