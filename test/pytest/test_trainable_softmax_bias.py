"""The softmax tables of a trainable project are unbiased by default; hls4ml's are selectable (measured on MNIST in a
software model: a systematic bias in p - y that pushes every logit down).

hls4ml's inverse table is addressed by the top 10 bits of the sum of the exponentials, held in ``fixed<18,8>``: half of
the table is for negative values and the positive half spans 0 to 128, so its bins are 0.25 wide over sums of 1 to 10, and
a bin is read at its lower edge: the probabilities add up to 0.999 to 1.244 over random logits.

First step (unsigned ``ufixed<18, I>``, ``I = ceil(log2(classes + 1))``, the integer bits that hold the largest sum): the
whole table spans 0 to ``2^I``, 0.999 to 1.014 for ten classes. That read each bin at its lower edge still: the mean of
sum(p) - 1 stayed at +0.0044 (+0.0023 to +0.0052 over logit spreads of 1 to 5), which over thousands of updates drove the
output weights and biases down.

Second step: the sum is held in ``ufixed<N, I, RND_CONV, SAT>`` with ``N`` the address bits
of the table (10 for 1024 entries), so converting the sum *is* the rounding of the address: each sum reads the entry of
the nearest grid point, ties to even, and the table entry is exactly that point. It costs no table and no operation that
the conversion did not already have. Ties to even matter: the sums are multiples of 2^-10 (the exponentials are held with
10 fraction bits), so a bin holds 64 of them and the one exactly half a bin away is a tie; ``RND`` (ties up) leaves the
mean at -0.00037, ``RND_CONV`` at -0.00006 for 1024 entries; the mean of ``RND_CONV`` is +0.00001 for 4096 and 16384.

Third step (the current default, test_trainable_softmax_rule.py): the inverse table has the entries the sums need, 16384
for ten classes (the address is as fine as the grid of the sums), which removes the bias that the first bin leaves on
peaked logits (+5e-4 to +8e-4 at 1024 entries). The tests of this file that name 1024 entries ask for them with
``InvTableSize`` or ``TableSize``.

``Model.SoftmaxTables: 'stock'`` (or the same key of a layer) keeps hls4ml's type: the stock softmax is an ablation (A9)
of the paper. A type given for the layer (``LayerName.<softmax>.Precision.inv_inp``) wins over both.

Ten classes, logits drawn from a normal distribution of standard deviation 2.5 on a grid of 2^-6, at ``fixed<16,6>``.
"""

from math import ceil, log2

import numpy as np
import pytest
from trainable_softmax_utils import softmax_project
from trainable_utils import compiler

from hls4ml.model.types import RoundingMode, SaturationMode
from hls4ml.trainable.config import ConfigError

LOGITS = np.round(np.random.default_rng(1).normal(0, 2.5, (400, 10)) * 64) / 64
EXACT = np.exp(LOGITS - LOGITS.max(1, keepdims=True))
EXACT /= EXACT.sum(1, keepdims=True)
STOCK = {'SoftmaxTables': 'stock'}
BAD = {'SoftmaxTables': 'exact'}


def _probabilities(tmp_path, io_type='io_parallel', trainable=True, **keys):
    compiler()
    hls_model = softmax_project(tmp_path, 'fixed<16,6>', io_type, trainable, classes=10, **keys)
    hls_model.compile()
    return hls_model.predict(LOGITS).reshape(EXACT.shape)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_default_of_a_trainable_project_adds_up_to_one(tmp_path, io_type):
    probabilities = _probabilities(tmp_path, io_type)
    sums = probabilities.sum(axis=1)
    assert 0.99 < sums.min() and sums.max() < 1.01  # -0.0075 to +0.0078 measured (-0.002 to +0.015 before the rounding)
    assert np.abs(probabilities - EXACT).max() < 0.0125  # 0.0097 measured, 0.0162 before it, 0.19 with hls4ml's tables


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('keys', [{'model_keys': STOCK}, {'probs': STOCK}], ids=['model', 'layer'])
def test_the_stock_key_gives_hls4mls_probabilities_bit_for_bit(tmp_path, io_type, keys):
    """Both the key of the model and the key of the layer; hls4ml's own forward pass is the reference."""
    trained = _probabilities(tmp_path / 'trained', io_type, **keys)
    stock = _probabilities(tmp_path / 'stock', io_type, trainable=False)
    np.testing.assert_array_equal(trained, stock)
    sums = stock.sum(axis=1)
    assert sums.max() > 1.2 and sums.min() > 0.99 and sums.mean() > 1.05  # the bias that the default removes


@pytest.mark.parametrize('classes', [1, 2, 3, 7, 8, 10, 16, 100])
def test_the_integer_bits_hold_the_largest_sum(tmp_path, classes):
    hls_model = softmax_project(tmp_path, 'fixed<16,6>', classes=classes)
    precision = hls_model.graph['probs'].get_attr('inv_inp_t').precision
    # as wide as the address of the inverse table (the sizing rule, test_trainable_softmax_rule.py: the integer bits of the
    # sum plus 10 fraction bits, at most 16): converting the sum rounds it to the nearest entry, ties to even
    integer = ceil(log2(classes + 1))
    assert (precision.signed, precision.width, precision.integer) == (False, min(16, integer + 10), integer)
    assert precision.rounding_mode == RoundingMode.RND_CONV and precision.saturation_mode == SaturationMode.SAT
    assert 2**precision.integer > classes  # the sum of the exponentials is at most the number of classes


@pytest.mark.parametrize('keys', [{'model_keys': STOCK}, {'probs': STOCK}], ids=['model', 'layer'])
def test_the_stock_key_leaves_the_type_of_hls4ml(tmp_path, keys):
    hls_model = softmax_project(tmp_path, 'fixed<16,6>', classes=10, **keys)
    assert str(hls_model.graph['probs'].get_attr('inv_inp_t').precision) == 'fixed<18,8,RND,SAT,0>'


@pytest.mark.parametrize('stock', [False, True], ids=['default', 'stock'])
def test_a_type_given_for_the_layer_wins(tmp_path, stock):
    probs = {'Precision': {'inv_inp': 'fixed<18,5,RND,SAT>'}}
    hls_model = softmax_project(tmp_path, 'fixed<16,6>', classes=10, probs=probs, model_keys=STOCK if stock else None)
    assert str(hls_model.graph['probs'].get_attr('inv_inp_t').precision) == 'fixed<18,5,RND,SAT,0>'


def test_a_project_that_is_not_trained_is_converted_as_hls4ml_does(tmp_path):
    hls_model = softmax_project(tmp_path, 'fixed<16,6>', trainable=False, classes=10)
    assert str(hls_model.graph['probs'].get_attr('inv_inp_t').precision) == 'fixed<18,8,RND,SAT,0>'


@pytest.mark.parametrize('keys', [{'model_keys': BAD}, {'probs': BAD}], ids=['model', 'layer'])
def test_an_unknown_table_mode_is_refused(tmp_path, keys):
    with pytest.raises(ConfigError, match='SoftmaxTables'):
        softmax_project(tmp_path, 'fixed<16,6>', classes=10, **keys)


def _config(model, helper, granularity):
    """A configuration as users write it: the backend named, which makes upstream's helper list the default of every type of
    every layer (``LayerName.<softmax>.Precision`` gets ``exp_table``, ``inv_table`` and ``inv_inp``, all hls4ml's own
    defaults, at granularity 'name'), then the training keys."""
    from hls4ml.trainable import config as tcfg
    from hls4ml.utils import config_from_keras_model

    if helper == 'ours':
        return tcfg.config_from_keras_model(
            model,
            granularity=granularity,
            optimizer='SGD',
            loss='categorical_crossentropy',
            batch_size=1,
            default_precision='fixed<16,6>',
            backend='Vivado',
        )
    config = config_from_keras_model(model, granularity=granularity, backend='Vivado', default_precision='fixed<16,6>')
    config['Model'].update({'Trainable': True, 'Optimizer': 'SGD', 'Losses': ['categorical_crossentropy'], 'BatchSize': 1})
    return config


def _convert_with(tmp_path, helper, granularity, edit=None, classes=10):
    import keras
    from trainable_utils import convert

    inp = keras.Input((classes,))
    model = keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(classes, name='logits')(inp)))
    config = _config(model, helper, granularity)
    if edit:
        edit(config)
    return convert(model, config, tmp_path / 'prj'), config


HELPERS = [(helper, granularity) for helper in ('upstream', 'ours') for granularity in ('model', 'name')]


@pytest.mark.parametrize('helper, granularity', HELPERS)
def test_the_unbiased_default_holds_for_a_configuration_a_helper_wrote(tmp_path, helper, granularity):
    """With the backend named, upstream's helper writes hls4ml's default ``inv_inp`` for the layer; it is not a choice."""
    hls_model, config = _convert_with(tmp_path, helper, granularity)
    if granularity == 'name':
        assert config['LayerName']['probs']['Precision']['inv_inp'] == 'fixed<18,8,RND,SAT,0>'  # what makes this test count
    assert str(hls_model.graph['probs'].get_attr('inv_inp_t').precision) == 'ufixed<14,4,RND_CONV,SAT,0>'


@pytest.mark.parametrize('helper, granularity', HELPERS)
def test_a_different_value_for_the_layer_still_wins(tmp_path, helper, granularity):
    def edit(config):
        config.setdefault('LayerName', {}).setdefault('probs', {}).setdefault('Precision', {})['inv_inp'] = (
            'fixed<18,5,RND,SAT>'
        )

    hls_model, _ = _convert_with(tmp_path, helper, granularity, edit)
    assert str(hls_model.graph['probs'].get_attr('inv_inp_t').precision) == 'fixed<18,5,RND,SAT,0>'


@pytest.mark.parametrize('helper, granularity', HELPERS)
def test_the_stock_key_gives_the_stock_tables_for_a_configuration_a_helper_wrote(tmp_path, helper, granularity):
    hls_model, _ = _convert_with(tmp_path, helper, granularity, lambda config: config['Model'].update(STOCK))
    assert str(hls_model.graph['probs'].get_attr('inv_inp_t').precision) == 'fixed<18,8,RND,SAT,0>'


def test_the_probabilities_add_up_to_one_for_a_configuration_with_the_backend_named(tmp_path):
    """The numbers of the default, from a configuration written the usual way (a software model measured it)."""
    compiler()
    logits_type = lambda config: config['LayerName']['logits']['Precision'].__setitem__('result', 'fixed<16,6>')  # noqa: E731
    hls_model, _ = _convert_with(tmp_path, 'upstream', 'name', logits_type)
    hls_model.compile()
    sums = hls_model.predict(LOGITS).reshape(EXACT.shape).sum(axis=1)
    # the results are 16 bits here (a step of 2^-10 each, ten of them): wider than at 32 bits, far from the 1.244 of hls4ml's
    assert 0.985 < sums.min() and sums.max() < 1.02


MANY = np.round(np.random.default_rng(7).normal(0, 2.5, (20000, 10)) * 64) / 64
MANY_EXACT = np.exp(MANY - MANY.max(1, keepdims=True))
MANY_EXACT /= MANY_EXACT.sum(1, keepdims=True)


def _many(tmp_path, io_type='io_parallel', table_size=None):
    compiler()
    probs = {'TableSize': table_size} if table_size else None
    hls_model = softmax_project(tmp_path, 'fixed<16,6>', io_type, classes=10, probs=probs)
    hls_model.compile()
    probabilities = hls_model.predict(MANY).reshape(MANY_EXACT.shape)
    return probabilities.sum(axis=1) - 1, np.abs(probabilities - MANY_EXACT)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_probabilities_have_no_systematic_bias_at_the_default_table_size(tmp_path, io_type):
    """Over 20000 random logits of ten classes: |mean(sum(p) - 1)| below 1e-4 (+0.0044 before the address was rounded,
    -0.00037 with ties up, -0.00006 with 1024 entries, about 1e-5 now that the inverse table has the entries of the sizing
    rule) and the largest error of a probability (0.0097 with 1024 entries, 0.0162 before the rounding)."""
    excess, error = _many(tmp_path, io_type)
    assert abs(excess.mean()) < 1e-4, excess.mean()
    assert error.max() < 0.0125, error.max()


@pytest.mark.parametrize('table_size', [4096, 16384])
def test_a_bigger_table_is_as_unbiased_and_more_exact(tmp_path, table_size):
    """The comparison: 4096 and 16384 entries (the address as wide as the table) keep the mean below 1e-4 and the largest
    error falls with the table (0.0097 at 1024, 0.0044, 0.0028)."""
    excess, error = _many(tmp_path, table_size=table_size)
    assert abs(excess.mean()) < 1e-4, excess.mean()
    assert error.max() < {4096: 0.0060, 16384: 0.0035}[table_size], error.max()


def test_an_explicit_table_size_gives_an_address_as_wide_as_the_table(tmp_path):
    for size in (256, 2048, 4096):  # an explicit TableSize sets both tables, so the address is as wide as the table
        hls_model = softmax_project(tmp_path / str(size), 'fixed<16,6>', classes=10, probs={'TableSize': size})
        assert hls_model.graph['probs'].get_attr('inv_inp_t').precision.width == int(log2(size))
