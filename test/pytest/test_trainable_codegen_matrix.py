"""HAR-CODEGEN: every layer kind generates and builds a training project in io_parallel and io_stream (for the Vivado and
the Vitis backend), every optimizer builds, and what cannot be trained is refused with a message that says why.

One small model per kind of layer that has a backward kernel today (the kind sits on the gradient path: a trainable layer
comes before it), generated and built in both io types and run for one epoch; the six update rules on a Dense network in
both io types; and the refusals, each checked for its message and for nothing having been written. The numbers are not
compared here (the tests of each row and the integration tests INT-M1 to INT-M5 do that); this is the matrix that says no
cell is missing. The one cell that cannot exist is relu6 in io_stream: hls4ml has no stream forward kernel for it, so the
cell asserts the refusal.
"""

import keras
import numpy as np
import pytest
from test_trainable_integration_m2 import OPTIMIZERS
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import BackwardSupportError, plan_backward

IMAGE = (6, 6, 2)


def _flat(h, units=2):
    return keras.layers.Dense(units, name='out')(keras.layers.Flatten(name='flat')(h))


def _image(layers_after_first, first=None):
    inp = keras.Input(IMAGE, name='x')
    h = (first or keras.layers.Conv2D(3, 3, name='conv'))(inp)
    for layer in layers_after_first:
        h = layer(h)
    return keras.Model(inp, h)


def _sequence(layers_after_first, first=None, second=None):
    inp = keras.Input((8, 2), name='x')
    h = (first or keras.layers.Conv1D(3, 3, name='conv'))(inp)
    if second is not None:
        h = second(h)
    for layer in layers_after_first:
        h = layer(h)
    return keras.Model(inp, h)


def _dense_relu():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Dense(5, activation='relu', name='hid')(inp)))


def _softmax():
    inp = keras.Input((4,), name='x')
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(inp)))


def _reshape():
    inp = keras.Input((4,), name='x')
    h = keras.layers.Reshape((2, 3), name='shape')(keras.layers.Dense(6, name='hid')(inp))
    return keras.Model(inp, _flat(h))


def _residual():
    inp = keras.Input((4,), name='x')
    h = keras.layers.Dense(4, name='a')(inp)
    branch = keras.layers.Dense(4, name='b')(keras.layers.Activation('relu', name='act')(h))
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Add(name='add')([h, branch])))


def _batchnorm():
    h = [
        keras.layers.BatchNormalization(name='bn'),
        keras.layers.Activation('relu', name='act'),
        keras.layers.Flatten(name='flat'),
    ]
    return _image(h + [keras.layers.Dense(2, name='out')])


def _after_pointwise(layer, *more):
    # a 1x1 convolution first (it reads the model input), so that the gradient has to pass the layer under test
    return _image(
        [layer, *more, keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')],
        first=keras.layers.Conv2D(3, 1, name='first'),
    )


MODELS = {
    'dense_relu': (_dense_relu, 'mse'),
    'softmax': (_softmax, 'categorical_crossentropy'),
    'reshape': (_reshape, 'mse'),
    'conv2d': (lambda: _image([keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')]), 'mse'),
    'conv2d_same_strided': (
        lambda: _image(
            [keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')],
            first=keras.layers.Conv2D(3, 3, strides=2, padding='same', name='conv'),
        ),
        'mse',
    ),
    'conv2d_pointwise': (
        lambda: _image(
            [keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')],
            first=keras.layers.Conv2D(4, 1, name='conv'),
        ),
        'mse',
    ),
    'maxpool2d': (
        lambda: _image(
            [keras.layers.MaxPooling2D(2, name='pool'), keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')]
        ),
        'mse',
    ),
    'avgpool2d': (
        lambda: _image(
            [
                keras.layers.AveragePooling2D(2, name='pool'),
                keras.layers.Flatten(name='flat'),
                keras.layers.Dense(2, name='out'),
            ]
        ),
        'mse',
    ),
    'gap2d': (lambda: _image([keras.layers.GlobalAveragePooling2D(name='gap'), keras.layers.Dense(2, name='out')]), 'mse'),
    'gmp2d': (lambda: _image([keras.layers.GlobalMaxPooling2D(name='gmp'), keras.layers.Dense(2, name='out')]), 'mse'),
    'upsample2d': (
        lambda: _image(
            [
                keras.layers.UpSampling2D((2, 3), name='up'),
                keras.layers.Flatten(name='flat'),
                keras.layers.Dense(2, name='out'),
            ]
        ),
        'mse',
    ),
    'upsample1d': (lambda: _upsample1d(), 'mse'),
    'conv1d': (lambda: _sequence([keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')]), 'mse'),
    'conv1d_same_strided': (
        lambda: _sequence(
            [keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')],
            first=keras.layers.Conv1D(3, 3, strides=2, padding='same', name='conv'),
        ),
        'mse',
    ),
    'tokens_dense': (
        lambda: _sequence(
            [keras.layers.Dense(4, name='tok'), keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')],
            first=keras.layers.Dense(3, name='first'),
        ),
        'mse',
    ),
    'layernorm': (
        lambda: _sequence(
            [
                keras.layers.LayerNormalization(name='ln'),
                keras.layers.Flatten(name='flat'),
                keras.layers.Dense(2, name='out'),
            ],
            first=keras.layers.Dense(3, name='first'),
        ),
        'mse',
    ),
    'multiheadattention': (lambda: _attention(), 'mse'),
    'gru': (lambda: _recurrent(keras.layers.GRU(5, name='rnn')), 'mse'),
    'gru_sequences': (lambda: _recurrent(keras.layers.GRU(5, return_sequences=True, name='rnn')), 'mse'),
    'lstm': (lambda: _recurrent(keras.layers.LSTM(5, name='rnn')), 'mse'),
    'dwconv1d': (
        lambda: _sequence(
            [keras.layers.Flatten(name='flat'), keras.layers.Dense(2, name='out')],
            first=keras.layers.Dense(3, name='first'),
            second=keras.layers.DepthwiseConv1D(3, padding='same', name='dw'),
        ),
        'mse',
    ),
    'gap1d': (
        lambda: _sequence([keras.layers.GlobalAveragePooling1D(name='gap'), keras.layers.Dense(2, name='out')]),
        'mse',
    ),
    'zeropad2d': (
        lambda: _after_pointwise(keras.layers.ZeroPadding2D(1, name='pad'), keras.layers.Conv2D(3, 3, name='conv')),
        'mse',
    ),
    'add': (_residual, 'mse'),
    'batchnorm': (_batchnorm, 'mse'),
    'depthwise_conv2d': (lambda: _after_pointwise(keras.layers.DepthwiseConv2D(3, padding='same', name='dw')), 'mse'),
    'separable_conv2d': (lambda: _after_pointwise(keras.layers.SeparableConv2D(4, 3, name='sep')), 'mse'),
    'relu6': (lambda: keras.Model(*_activation_io('relu6')), 'mse'),
    'gelu': (lambda: keras.Model(*_activation_io('gelu')), 'mse'),
    'swish': (lambda: keras.Model(*_activation_io('swish')), 'mse'),
    'tanh': (lambda: keras.Model(*_activation_io('tanh')), 'mse'),
    'tanh_output': (lambda: keras.Model(*_activation_io('tanh', dense_after=False)), 'mse'),
    'selu': (lambda: keras.Model(*_activation_io('selu')), 'mse'),
    'leaky_relu': (lambda: keras.Model(*_activation_io(keras.layers.LeakyReLU(name='act'))), 'mse'),
    'sigmoid': (lambda: keras.Model(*_activation_io('sigmoid')), 'mse'),
    'sigmoid_output': (lambda: keras.Model(*_activation_io('sigmoid', dense_after=False)), 'mse'),
    # the losses: each on the output it needs (a sigmoid and a softmax output are fused with the loss)
    'loss_mae': (_dense_relu, 'mae'),
    'loss_mape': (_dense_relu, 'mape'),
    'loss_msle': (_dense_relu, 'msle'),
    'loss_cosine_similarity': (_dense_relu, 'cosine_similarity'),
    'loss_kl_divergence': (_dense_relu, 'kl_divergence'),
    'loss_kl_divergence_softmax': (_softmax, 'kl_divergence'),
    'loss_sparse_categorical_crossentropy': (_softmax, 'sparse_categorical_crossentropy'),
    'loss_categorical_focal_crossentropy': (_softmax, 'categorical_focal_crossentropy'),
    'loss_binary_crossentropy': (lambda: keras.Model(*_activation_io('sigmoid', dense_after=False)), 'binary_crossentropy'),
    'loss_binary_focal_crossentropy': (
        lambda: keras.Model(*_activation_io('sigmoid', dense_after=False)),
        'binary_focal_crossentropy',
    ),
    'loss_binary_crossentropy_from_logits': (_dense_relu, 'binary_crossentropy_from_logits'),
    'loss_binary_focal_crossentropy_from_logits': (_dense_relu, 'binary_focal_crossentropy_from_logits'),
}


def _recurrent(layer):
    inp = keras.Input((6, 4), name='x')
    h = layer(keras.layers.Dense(4, name='first')(inp))
    if len(h.shape) == 3:
        h = keras.layers.Flatten(name='flat')(h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(h))


def _attention():
    inp = keras.Input((4, 6), name='x')
    h = keras.layers.Dense(6, name='first')(inp)
    h = keras.layers.MultiHeadAttention(num_heads=2, key_dim=3, name='mha')(h, h)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(h)))


def _upsample1d():
    inp = keras.Input((4,), name='x')
    h = keras.layers.Reshape((2, 3), name='tokens')(keras.layers.Dense(6, name='hid')(inp))
    return keras.Model(inp, _flat(keras.layers.UpSampling1D(2, name='up')(h)))


def _activation_io(activation, dense_after=True):
    # a Dense layer first, so that the gradient has to pass the activation (a name, or a layer)
    inp = keras.Input((4,), name='x')
    layer = keras.layers.Activation(activation, name='act') if isinstance(activation, str) else activation
    h = layer(keras.layers.Dense(5, name='hid')(inp))
    return inp, keras.layers.Dense(2, name='out')(h) if dense_after else h


def _data(model, loss, n=8):
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(-1, 1, (n, int(np.prod(model.input_shape[1:])))) * 256) / 256
    width = int(np.prod(model.output_shape[1:]))
    if loss in ('categorical_crossentropy', 'categorical_focal_crossentropy'):
        y = np.eye(width)[rng.integers(0, width, n)]
    elif loss == 'sparse_categorical_crossentropy':
        y = rng.integers(0, width, (n, 1)).astype(float)  # the index of the class
    elif loss.startswith('binary_'):
        y = (rng.uniform(size=(n, width)) < 0.5).astype(float)
    elif loss == 'mape':
        y = rng.choice([-1.0, 1.0], (n, width)) * rng.uniform(0.5, 1.5, (n, width))  # away from zero
    elif loss == 'msle':
        y = rng.uniform(0.1, 2.0, (n, width))
    elif loss == 'kl_divergence':
        y = rng.dirichlet(np.ones(width), n)
    else:
        y = rng.uniform(-1, 1, (n, width))
    return x, y


def _softmax_table(config):
    config['LayerName']['logits']['Precision']['result'] = 'fixed<24,4,RND,SAT>'
    config['LayerName']['probs']['table_size'] = 4096


def _generate_and_build(tmp_path, model, loss, io_type, optimizer, backend='Vivado'):
    keras.utils.set_random_seed(0)
    x, y = _data(model, loss)
    edit = _softmax_table if any(layer.name == 'probs' for layer in model.layers) else None  # a softmax output
    bench = Bench(tmp_path, model, x, y, optimizer, loss=loss, batch_size=4, edit=edit, io_type=io_type, backend=backend)
    assert bench.exe.exists()  # generated and built
    bench.run('smoke', epochs=1, seed=1)  # and it runs


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('kind', sorted(MODELS))
def test_every_kind_of_layer_generates_and_builds(tmp_path, kind, io_type, backend):
    compiler()
    factory, loss = MODELS[kind]
    keras.utils.set_random_seed(0)
    if kind == 'relu6' and io_type == 'io_stream':
        # the one cell that cannot exist: hls4ml has no stream forward kernel for relu6, so the project is refused
        _refused(tmp_path, factory(), io_type, 'io_stream forward kernel', backend=backend)
        return
    _generate_and_build(tmp_path, factory(), loss, io_type, {'name': 'SGD', 'learning_rate': 2**-5}, backend)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('rule', sorted(OPTIMIZERS))
def test_every_update_rule_generates_and_builds(tmp_path, rule, io_type, backend):
    compiler()
    keras.utils.set_random_seed(0)
    _generate_and_build(tmp_path, _dense_relu(), 'mse', io_type, OPTIMIZERS[rule], backend)


def _refused(tmp_path, model, io_type, message, prepare=None, backend='Vivado'):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    hls_model = convert(model, config, tmp_path / 'prj', io_type=io_type, backend=backend)
    if prepare:
        prepare(hls_model)
    with pytest.raises(BackwardSupportError, match=message):
        plan_backward(hls_model)
    with pytest.raises(BackwardSupportError, match=message):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware' / 'training').exists()  # nothing of the training project was written


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_layer_without_a_backward_kernel_is_refused_and_the_message_names_the_row(tmp_path, io_type):
    # a softmax that is not the output of a cross-entropy model: its Jacobian is not the identity and it has no kernel
    inp = keras.Input((6,), name='x')
    h = keras.layers.Softmax(name='hidden_softmax')(keras.layers.Dense(5, name='hid')(inp))
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(h))
    _refused(tmp_path, model, io_type, 'SOFTMAX-BWD-P')


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_dilated_convolution_is_refused(tmp_path, io_type):
    # hls4ml cannot convert most dilated convolutions (the attribute is set by hand, as in test_trainable_conv2d_variants.py)
    inp = keras.Input((8, 8, 1), name='x')
    model = keras.Model(inp, keras.layers.Conv2D(2, 3, name='dilated')(inp))

    def dilate(hls_model):
        next(layer for layer in hls_model.get_layers() if layer.name == 'dilated').set_attr('dilation', 2)

    _refused(tmp_path, model, io_type, 'dilated.*dilation', prepare=dilate)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_depth_multiplier_above_one_is_refused(tmp_path, io_type):
    model = _after_pointwise(keras.layers.DepthwiseConv2D(3, depth_multiplier=2, name='dw'))
    _refused(tmp_path, model, io_type, 'depth multiplier')
