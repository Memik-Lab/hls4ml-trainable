"""Keras as the oracle of the training firmware.

``train`` replays what the test bench did (its sample order, its batch size) with Keras' own optimizer on a clone of
the model and returns the weights; ``assert_close`` compares the firmware's weights with them in one of three
tolerance tiers.

Where the firmware differs from Keras by design the difference is documented here:

* The loss is the *sum* over the outputs of a sample, then the mean over the batch (the firmware keeps the sum:
  averaging over the outputs would cost precision in fixed point). ``mse`` here is therefore ``n_out`` times Keras'
  ``mse`` (and so are ``mae``, ``mape``, ``msle`` and the binary cross-entropies); for cross-entropy, KL divergence and
  cosine similarity (a sum over the classes, a scalar) the two agree.
* Adam is Keras' Adam, including its epsilon (applied to the square root of the uncorrected second moment).

Tolerance tiers: the largest error of a weight tensor relative to the largest weight update that the oracle makes.

* ``wide``: wide fixed-point formats, checking that the algorithm is exact: 1e-4.
* ``narrow``: the narrower formats of the behavior tests: 2e-2.
* ``table``: operations that read lookup tables (softmax, tanh, sigmoid, attention): 5e-2.
"""

import keras
import numpy as np

TIERS = {'wide': 1e-4, 'narrow': 2e-2, 'table': 5e-2}


# the binary cross-entropies: name -> (Keras loss, from logits); the output of a model with the first two is a sigmoid
BINARY_LOSSES = {
    'binary_crossentropy': (keras.losses.binary_crossentropy, False),
    'binary_focal_crossentropy': (keras.losses.binary_focal_crossentropy, False),
    'binary_crossentropy_from_logits': (keras.losses.binary_crossentropy, True),
    'binary_focal_crossentropy_from_logits': (keras.losses.binary_focal_crossentropy, True),
}


def loss_function(name):
    """The loss as the firmware defines it (see the module docstring)."""
    if name == 'mse':

        def sum_mse(y_true, y_pred):
            return keras.ops.sum(keras.ops.square(y_true - y_pred), axis=-1)

        return sum_mse
    if name == 'mae':

        def sum_mae(y_true, y_pred):
            return keras.ops.sum(keras.ops.abs(y_true - y_pred), axis=-1)

        return sum_mae
    if name in ('mape', 'msle'):
        keras_loss = {
            'mape': keras.losses.mean_absolute_percentage_error,
            'msle': keras.losses.mean_squared_logarithmic_error,
        }[name]

        def sum_loss(y_true, y_pred):
            return y_pred.shape[-1] * keras_loss(y_true, y_pred)

        return sum_loss
    if name == 'categorical_crossentropy':
        return keras.losses.categorical_crossentropy
    if name in BINARY_LOSSES:
        keras_loss, from_logits = BINARY_LOSSES[name]

        def sum_binary(y_true, y_pred):
            return y_pred.shape[-1] * keras_loss(y_true, y_pred, from_logits=from_logits)

        return sum_binary
    if name == 'sparse_categorical_crossentropy':
        return keras.losses.sparse_categorical_crossentropy  # the label is the index of the class
    if name == 'categorical_focal_crossentropy':
        return keras.losses.categorical_focal_crossentropy  # at Keras' defaults (alpha 0.25, gamma 2)
    if name == 'kl_divergence':
        return keras.losses.kl_divergence  # already a sum over the classes
    if name == 'cosine_similarity':
        return keras.losses.cosine_similarity  # a scalar per sample
    raise ValueError(f'no oracle loss for {name!r}')


def _optimizer(config):
    params = dict(config)
    return getattr(keras.optimizers, params.pop('name'))(**params)


# a MultiHeadAttention layer has four kernels and four biases, in Keras' order
MHA_TENSORS = (
    'query_kernel',
    'query_bias',
    'key_kernel',
    'key_bias',
    'value_kernel',
    'value_bias',
    'output_kernel',
    'output_bias',
)


# GRU, LSTM and SimpleRNN: the kernel, the recurrent kernel and the bias (a GRU with reset_after has the two biases
# stacked, (2, 3H))
RECURRENT_LAYERS = ('GRU', 'LSTM', 'SimpleRNN')
RECURRENT_TENSORS = ('kernel', 'recurrent_kernel', 'bias')
# a Bidirectional layer: those of the forward cell and then those of the backward one
BIDIRECTIONAL_TENSORS = tuple(f'{d}_{name}' for d in ('forward', 'backward') for name in RECURRENT_TENSORS)


def weights_of(model):
    """Layer name -> {'kernel': array, 'bias': array}, for the layers with weights; a layer without a bias has no 'bias'.

    A MultiHeadAttention layer has the eight tensors of ``MHA_TENSORS``."""
    out = {}
    for layer in model.layers:
        values = layer.get_weights()
        if not values:
            continue
        if type(layer).__name__ == 'MultiHeadAttention':
            out[layer.name] = {name: value.astype('float64') for name, value in zip(MHA_TENSORS, values)}
            continue
        if type(layer).__name__ in RECURRENT_LAYERS:
            out[layer.name] = {name: value.astype('float64') for name, value in zip(RECURRENT_TENSORS, values)}
            continue
        if type(layer).__name__ == 'Bidirectional':
            out[layer.name] = {name: value.astype('float64') for name, value in zip(BIDIRECTIONAL_TENSORS, values)}
            continue
        out[layer.name] = {'kernel': values[0].astype('float64')}
        if len(values) > 1:
            out[layer.name]['bias'] = values[1].astype('float64')
    return out


def layer_weights(layer, dumped):
    """The list for ``layer.set_weights`` from a dict of the form ``weights_of`` makes (the inverse of it)."""
    if type(layer).__name__ == 'MultiHeadAttention':
        return [dumped[name] for name in MHA_TENSORS]
    if type(layer).__name__ in RECURRENT_LAYERS:
        return [dumped[name] for name in RECURRENT_TENSORS]
    if type(layer).__name__ == 'Bidirectional':
        return [dumped[name] for name in BIDIRECTIONAL_TENSORS]
    return [dumped[name] for name in ('kernel', 'bias') if name in dumped]


def _clone(model):
    copy = keras.models.clone_model(model)
    copy.set_weights(model.get_weights())
    return copy


def train_epochs(model, x, y, orders, batch_size, optimizer, loss):
    """Train a clone with Keras, one entry of ``orders`` per epoch (each a list of batches of sample indices).

    Returns the weights after every epoch; ``model`` itself is left as it was.
    """
    copy = _clone(model)
    copy.compile(optimizer=_optimizer(optimizer), loss=loss_function(loss))
    label_shape = (
        (1,) if loss == 'sparse_categorical_crossentropy' else copy.output_shape[1:]
    )  # a sparse label is one number
    history = []
    for epoch in orders:
        for batch in epoch:
            assert len(batch) == batch_size, 'the test bench only runs full batches'
            copy.train_on_batch(
                np.asarray(x)[batch].reshape((-1, *copy.input_shape[1:])),
                np.asarray(y)[batch].reshape((-1, *label_shape)),
            )
        history.append(weights_of(copy))
    return history


def train(model, x, y, order, batch_size, optimizer, loss):
    """One epoch of ``train_epochs``: ``order`` is a list of batches; returns the weights after it."""
    return train_epochs(model, x, y, [order], batch_size, optimizer, loss)[0]


def closeness(got, want, start):
    """Per tensor ('layer/name'): the largest error against the oracle, the largest update the oracle made from ``start``,
    and their ratio (a tensor that does not move, one whose largest update is below 1e-7 (the key bias of an attention layer,
    whose gradient is zero up to rounding), is judged by its error as it is)."""
    report = {}
    for layer, tensors in want.items():
        for name, expected in tensors.items():
            update = float(np.max(np.abs(np.asarray(expected) - np.asarray(start[layer][name]))))
            error = float(np.max(np.abs(np.asarray(got[layer][name]) - np.asarray(expected))))
            report[f'{layer}/{name}'] = {
                'error': error,
                'update': update,
                'ratio': error / (update if update > 1e-7 else 1.0),
            }
    return report


def assert_close(got, want, start, tier='wide'):
    """Check weights (nested dicts as in ``weights_of``) against the oracle's, relative to the update made from ``start``."""
    if tier not in TIERS:
        raise ValueError(f'unknown tier {tier!r}; use one of {sorted(TIERS)}')
    errors = [
        f'{tensor}: error {item["error"]:.3g} is {item["ratio"]:.3g} of the update {item["update"]:.3g} '
        f'(tier {tier}: {TIERS[tier]})'
        for tensor, item in closeness(got, want, start).items()
        if item['ratio'] > TIERS[tier]
    ]
    assert not errors, '; '.join(errors)
