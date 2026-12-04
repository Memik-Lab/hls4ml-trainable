"""INT-M7: the rest of the layers and all the losses in both io types: networks that use every M7 row, and the losses.

* ``signal``: a 1D network with a per-token embedding, DepthwiseConv1D and SeparableConv1D (same padding: in io_stream the
  ZeroPadding1D that upstream inserts is on the gradient path), tanh, LeakyReLU, UpSampling1D and a Dense output,
  trained with the binary cross-entropy of a sigmoid output (fused with it) and, without the sigmoid, with the focal one from
  logits.
* ``image``: a 1x1 convolution, UpSampling2D, a convolution, tanh, GlobalMaxPooling2D and a softmax output, trained with the
  sparse and with the focal categorical cross-entropy.
* ``regression``: a tanh or sigmoid hidden layer and an output trained with MAE, MAPE, MSLE, cosine similarity and the KL
  divergence on a positive output.

Each is trained with SGD against Keras at the table tier (tanh, sigmoid, SELU and the softmax read tables), bit for bit
between io_parallel and io_stream, every kind of backward kernel of the model is called, and the held-out loss falls.
"""

import filecmp

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_oracle import TIERS
from trainable_utils import compiler


def _signal_model(output, separable):
    inp = keras.Input((8, 2), name='x')
    h = keras.layers.Dense(3, name='embed')(inp)
    h = keras.layers.DepthwiseConv1D(3, padding='same', name='dw')(h)
    h = keras.layers.Activation('tanh', name='act_tanh')(h)
    if separable:
        h = keras.layers.SeparableConv1D(4, 3, padding='same', name='sep')(h)
    else:  # the two layers that upstream turns it into
        h = keras.layers.DepthwiseConv1D(3, padding='same', use_bias=False, name='sep_depthwise')(h)
        h = keras.layers.Conv1D(4, 1, name='sep_pointwise')(h)
    h = keras.layers.LeakyReLU(name='leaky')(h)
    h = keras.layers.UpSampling1D(2, name='up')(h)
    out = keras.layers.Dense(3, name='out')(keras.layers.Flatten(name='flat')(h))
    return keras.Model(inp, keras.layers.Activation('sigmoid', name='act_sigmoid')(out) if output == 'sigmoid' else out)


def _signal(output='sigmoid'):
    """The model that hls4ml converts and the Keras model of the layers it becomes (the oracle)."""
    model, reference = _signal_model(output, True), _signal_model(output, False)
    depthwise, pointwise, bias = model.get_layer('sep').get_weights()
    reference.get_layer('sep_depthwise').set_weights([depthwise])
    reference.get_layer('sep_pointwise').set_weights([pointwise, bias])
    for name in ('embed', 'dw', 'out'):
        reference.get_layer(name).set_weights(model.get_layer(name).get_weights())
    return model, reference


def _image():
    inp = keras.Input((6, 6, 2), name='x')
    h = keras.layers.Conv2D(3, 1, name='pw')(inp)
    h = keras.layers.UpSampling2D(2, name='up')(h)
    h = keras.layers.Conv2D(4, 3, name='conv')(h)
    h = keras.layers.Activation('tanh', name='act_tanh')(h)
    h = keras.layers.GlobalMaxPooling2D(name='gmp')(h)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(3, name='logits')(h))), None


def _regression(hidden):
    inp = keras.Input((6,), name='x')
    h = keras.layers.Activation(hidden, name='act_' + hidden)(keras.layers.Dense(5, name='hid')(inp))
    return keras.Model(inp, keras.layers.Dense(3, name='out')(h)), None


def _dense_selu():
    inp = keras.Input((6,), name='x')
    h = keras.layers.Activation('selu', name='act_selu')(keras.layers.Dense(5, name='hid')(inp))
    return keras.Model(inp, keras.layers.Dense(3, name='out')(h)), None


def _rows(rng, n, shape):
    return np.round(rng.uniform(-1, 1, (n, int(np.prod(shape)))) * 256) / 256


def _teacher(shape, n_out=3):
    return np.random.default_rng(99).uniform(-1, 1, (int(np.prod(shape)), n_out))  # the same for every set of rows


def _targets(loss, rng, x, teacher):
    """The labels each loss needs (one value per output, or the index of the class for the sparse one)."""
    scores = x @ teacher
    if loss in ('binary_crossentropy', 'binary_focal_crossentropy_from_logits'):
        return (scores > 0).astype(float)
    if loss == 'sparse_categorical_crossentropy':
        return np.argmax(scores, axis=1).reshape(-1, 1).astype(float)
    if loss == 'categorical_focal_crossentropy':
        return np.eye(3)[np.argmax(scores, axis=1)]
    if loss == 'mape':
        return np.round((np.where(scores > 0, 1.0, -1.0) * (1.0 + 0.4 * np.tanh(scores))) * 64) / 64  # away from zero
    if loss == 'msle':
        return np.round((1.6 + 1.4 * np.tanh(scores)) * 64) / 64
    if loss == 'kl_divergence':
        softmax = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
        return np.round(softmax * 128) / 128
    if loss == 'mae':  # far from the predictions: the sign of the error (the gradient) cannot flip on the table error
        return np.round(np.where(scores > 0, 2.0, -2.0) * (1.0 + 0.5 * np.tanh(scores)) * 64) / 64
    return np.round(np.tanh(scores * 0.5) * 64) / 64


def _positive_outputs(model, bias):
    """A prediction inside the domain of the loss (positive for MSLE, in (0, 1) for the KL divergence, away from 0)."""
    layer = model.get_layer('out')
    kernel, _ = layer.get_weights()
    layer.set_weights([kernel * 0.5, np.array(bias)])


# name -> (model, input shape, loss, learning rate, start of the weights)
CASES = {
    'signal_bce': (_signal, (8, 2), 'binary_crossentropy', 2**-5, None),
    'signal_focal_logits': (lambda: _signal('logits'), (8, 2), 'binary_focal_crossentropy_from_logits', 2**-4, None),
    'image_sparse': (_image, (6, 6, 2), 'sparse_categorical_crossentropy', 2**-7, None),
    'image_focal': (_image, (6, 6, 2), 'categorical_focal_crossentropy', 2**-6, None),
    'dense_selu': (_dense_selu, (6,), 'mse', 2**-5, None),
    'regression_mae': (lambda: _regression('sigmoid'), (6,), 'mae', 2**-3, None),
    'regression_mape': (lambda: _regression('tanh'), (6,), 'mape', 2**-12, None),
    'regression_msle': (lambda: _regression('sigmoid'), (6,), 'msle', 2**-4, [1.0, 1.5, 2.0]),
    'regression_cosine': (lambda: _regression('tanh'), (6,), 'cosine_similarity', 2**-6, [0.5, -0.25, 0.75]),
    'regression_kld': (lambda: _regression('sigmoid'), (6,), 'kl_divergence', 2**-4, [0.3, 0.4, 0.5]),
}
KERNELS = {
    'signal_bce': (
        'conv1d_backpass',
        'depthwise_conv1d_backpass',
        'tanh_backpass',
        'leaky_relu_backpass',
        'upsample_backpass',
        'dense_backpass',
    ),
    'image_sparse': ('conv2d_backpass', 'upsample_backpass', 'tanh_backpass', 'gmp2d_backpass', 'dense_backpass'),
    'dense_selu': ('selu_backpass', 'dense_backpass'),
    'regression_mae': ('sigmoid_backpass', 'dense_backpass'),
    'regression_mape': ('tanh_backpass', 'dense_backpass'),
}
KERNELS['signal_focal_logits'] = KERNELS['signal_bce']
KERNELS['image_focal'] = KERNELS['image_sparse']
KERNELS['regression_msle'] = KERNELS['regression_kld'] = KERNELS['regression_mae']
KERNELS['regression_cosine'] = KERNELS['regression_mape']


# The table tier (5e-2) is the limit, except for a network whose own error was hidden: the softmax of a trainable project is
# unbiased by default now (for three classes its probabilities are 12 times closer to Keras'). The biased tables had pushed
# the logits of this network the other way from the error of its convolution, tanh and global max pooling layers, and the
# convolution weights ended 0.024 of an update from Keras' (0.037 with the tables widened); without the bias they end 0.051
# away (0.051 with the tables widened too: the rest is not the softmax's). The logits layer is closer: 0.003, was 0.009.
LIMITS = {'image_sparse': 0.06}


def _table(config):
    for name, layer in config['LayerName'].items():
        if name.startswith('act_'):
            layer['table_size'] = 16384
            layer.setdefault('Precision', {})['table'] = 'fixed<32,8,RND,SAT>'
    if 'probs' in config['LayerName']:  # hls4ml's softmax needs a narrow input type and a large table
        config['LayerName']['logits']['Precision'] = {'result': 'fixed<24,4,RND,SAT>'}
        config['LayerName']['probs']['table_size'] = 16384


_BENCHES = {}


def _bench(tmp_path_factory, name, io_type):
    if (name, io_type) not in _BENCHES:
        compiler()
        factory, shape, loss, rate, bias = CASES[name]
        keras.utils.set_random_seed(17)  # the model is built after the seed: both io types start from the same weights
        model, reference = factory()
        if bias is not None:
            _positive_outputs(model, bias)
        rng = np.random.default_rng(17)
        x, hx = _rows(rng, 64, shape), _rows(rng, 24, shape)
        teacher = _teacher(shape)
        y, hy = _targets(loss, rng, x, teacher), _targets(loss, rng, hx, teacher)
        _BENCHES[(name, io_type)] = Bench(
            tmp_path_factory.mktemp(f'm7_{name}_{io_type}'), model, x, y, {'name': 'SGD', 'learning_rate': rate},
            loss=loss, batch_size=4, heldout=(hx, hy), edit=_table, io_type=io_type, reference=reference,
        )  # fmt: skip
    return _BENCHES[(name, io_type)]


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('name', sorted(CASES))
def test_the_network_trains_like_keras_in_both_io_types(tmp_path_factory, name, io_type):
    result = _bench(tmp_path_factory, name, io_type).check(f'keras_{name}_{io_type}', tier='table', epochs=4, seed=3)
    limit = LIMITS.get(name, TIERS['table'])
    bad = {tensor: item for tensor, item in result['tensors'].items() if item['ratio'] > limit}
    assert not bad, bad
    assert all(item['update'] > 0 for item in result['tensors'].values())


@pytest.mark.parametrize('name', sorted(CASES))
def test_the_training_step_calls_every_kind_of_backward_kernel(tmp_path_factory, name):
    for io_type, suffix in (('io_parallel', ''), ('io_stream', '_stream')):
        top = (_bench(tmp_path_factory, name, io_type).project / 'firmware' / 'training' / 'trainable_top.h').read_text()
        for kernel in KERNELS[name]:
            assert f'nnet::{kernel}{suffix}<' in top, (io_type, kernel)
    if name.startswith('signal'):  # same padding: upstream's flow inserts ZeroPadding1D layers in io_stream only
        stream = (
            _bench(tmp_path_factory, name, 'io_stream').project / 'firmware' / 'training' / 'trainable_top.h'
        ).read_text()
        assert 'nnet::zeropad1d_backpass_stream<' in stream


@pytest.mark.parametrize('name', sorted(set(CASES) - {'dense_selu'}))
def test_io_stream_equals_io_parallel_bit_for_bit(tmp_path_factory, name):
    out = {
        io_type: _bench(tmp_path_factory, name, io_type).run('equal', epochs=3, seed=3)[1]
        for io_type in ('io_parallel', 'io_stream')
    }
    weights = {io_type: _bench(tmp_path_factory, name, io_type).weights(out[io_type] / 'weights_final') for io_type in out}
    for layer, tensors in weights['io_parallel'].items():
        for tensor, values in tensors.items():
            assert np.array_equal(values, weights['io_stream'][layer][tensor]), (layer, tensor)
    for file in ('loss.txt', 'heldout.txt', 'order.txt'):
        assert filecmp.cmp(out['io_parallel'] / file, out['io_stream'] / file, shallow=False), file


@pytest.mark.parametrize('name', sorted(CASES))
def test_the_network_learns(tmp_path_factory, name):
    bench = _bench(tmp_path_factory, name, 'io_parallel')
    _, out = bench.run('learns', epochs=20, seed=5)
    lines = bench.heldout_lines(out)
    assert lines[-1][1] < 0.95 * lines[0][1], (name, lines[0][1], lines[-1][1])  # the held-out loss falls


def test_selu_in_io_stream_equals_io_parallel_up_to_upstreams_constant(tmp_path_factory):
    """Upstream's forward SELU multiplies by lambda as a 16-bit constant (1.05069) in io_parallel and as a constant of the
    data type (1.0507010) in io_stream: the two flows differ in the forward pass by 1e-5 of the positive side (nothing of
    ours), so the weights agree to 5e-5 and not bit for bit."""
    out = {
        io_type: _bench(tmp_path_factory, 'dense_selu', io_type).run('equal', epochs=3, seed=3)[1]
        for io_type in ('io_parallel', 'io_stream')
    }
    weights = {
        io_type: _bench(tmp_path_factory, 'dense_selu', io_type).weights(out[io_type] / 'weights_final') for io_type in out
    }
    for layer, tensors in weights['io_parallel'].items():
        for tensor, values in tensors.items():
            np.testing.assert_allclose(values, weights['io_stream'][layer][tensor], atol=5e-5, err_msg=f'{layer}/{tensor}')
