"""EMBED-BWD-P: Embedding backward, the gradient of the outputs is summed into the rows of the table that read them, against
Keras.

The indices are the model input (ap_uint<4> here, as in hls4ml's own test): they have no gradient. A row that two outputs
read gets the sum of their gradients; a row that no index of the batch reads gets zero, and stays where it is under SGD.
"""

import keras
import numpy as np
import pytest
from trainable_harness import Bench
from trainable_utils import compiler, convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable.backward import plan_backward

VOCAB, DIM, TOKENS = 11, 4, 6
USED = 9  # the data uses the rows 0 .. 8: rows 9 and 10 are never read


def _model(head='flatten'):
    inp = keras.Input((TOKENS,), name='x', dtype='int32')
    table = keras.layers.Embedding(VOCAB, DIM, name='emb')(inp)
    pooled = (
        keras.layers.Flatten(name='flat')(table)
        if head == 'flatten'
        else keras.layers.GlobalAveragePooling1D(name='gap')(table)
    )
    return keras.Model(inp, keras.layers.Dense(2, name='out')(pooled))


@keras.saving.register_keras_serializable(package='trainable_tests')
class DenseEmbedding(keras.layers.Layer):
    """An Embedding whose table has a dense gradient (a one-hot product): the oracle of a rule with memory. Keras' own layer
    gives the table a sparse gradient, one slice per index, and its Adam adds the squares of the slices of an index that a
    batch repeats (v grows by 2 g^2 where the dense rule has (2 g)^2), so its step is not Adam's on the summed gradient."""

    def __init__(self, input_dim, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.input_dim, self.output_dim = input_dim, output_dim

    def build(self, input_shape):
        self.embeddings = self.add_weight(shape=(self.input_dim, self.output_dim), initializer='uniform', name='embeddings')

    def call(self, x):
        return keras.ops.matmul(keras.ops.one_hot(keras.ops.cast(x, 'int32'), self.input_dim), self.embeddings)

    def get_config(self):
        return {**super().get_config(), 'input_dim': self.input_dim, 'output_dim': self.output_dim}


def _dense_reference(model):
    inp = keras.Input((TOKENS,), name='x', dtype='int32')
    table = DenseEmbedding(VOCAB, DIM, name='emb')(inp)
    reference = keras.Model(inp, keras.layers.Dense(2, name='out')(keras.layers.Flatten(name='flat')(table)))
    reference.set_weights(model.get_weights())
    return reference


def _indices(config):
    config['LayerName']['x']['Precision']['result'] = 'ap_uint<4>'


def data(rows=8):
    rng = np.random.default_rng(0)
    x = rng.integers(0, USED, (rows, TOKENS)).astype(float)
    x[0] = [3, 3, 3, 5, 5, 0]  # an index that three outputs of a sample read
    return x, np.tanh(rng.uniform(-1, 1, (rows, 2)))


@pytest.mark.parametrize('head', ['flatten', 'gap'])
def test_the_embedding_is_in_the_plan_with_its_table_trained(tmp_path, head):
    model = _model(head)
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    _indices(config)
    hls_model = convert(model, config, tmp_path / 'prj')
    plan = plan_backward(hls_model)
    names = [(step.layer.name, step.kind.name) for step in plan]
    assert names[-1] == ('emb', 'embedding') and names[0] == ('out', 'dense')


@pytest.mark.parametrize('head', ['flatten', 'gap'])
def test_a_table_trains_like_keras_and_unread_rows_stay(tmp_path, head):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model(head)
    x, y = data()
    bench = Bench(tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-4}, batch_size=4, edit=_indices)
    result = bench.check('sgd', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['emb/kernel']['update'] > 1e-3
    _, out = bench.run('rows', epochs=4, seed=1)
    table, start = bench.weights(out / 'weights_final')['emb']['kernel'], bench.start['emb']['kernel']
    assert (table[USED:] == start[USED:]).all()  # rows no index reads
    assert (table[:USED] != start[:USED]).any(axis=1).all()  # every row that was read has moved


def test_a_table_trains_like_keras_with_adam(tmp_path):
    compiler()
    keras.utils.set_random_seed(0)
    x, y = data()
    model = _model()
    bench = Bench(
        tmp_path,
        model,
        x,
        y,
        {'name': 'Adam', 'learning_rate': 2**-6},
        batch_size=4,
        edit=_indices,
        reference=_dense_reference(model),
    )
    result = bench.check('adam', tier='narrow', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['emb/kernel']['update'] > 1e-3


def test_a_frozen_table_stays_and_the_layers_after_it_train(tmp_path):
    compiler()
    keras.utils.set_random_seed(0)
    model = _model()
    reference = keras.models.clone_model(model)
    reference.set_weights(model.get_weights())
    reference.get_layer('emb').trainable = False
    x, y = data()

    def freeze(config):
        _indices(config)
        config['LayerName']['emb']['Trainable'] = False

    bench = Bench(
        tmp_path, model, x, y, {'name': 'SGD', 'learning_rate': 2**-4}, batch_size=4, edit=freeze, reference=reference
    )
    result = bench.check('frozen', tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    assert result['tensors']['emb/kernel']['update'] == 0
    assert result['tensors']['out/kernel']['update'] > 1e-3
