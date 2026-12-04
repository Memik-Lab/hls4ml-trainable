"""The size of the inverse softmax table of a trainable project follows a rule.

The inverse table is addressed by the sum of the exponentials rounded to the nearest entry (``inv_inp``, see
``test_trainable_softmax_bias.py``). The largest class has the exponential 1, so the sum is at least 1, and for a peaked
(trained) model its excess over 1 is below half a bin of the address: it reads the entry for 1.0 and the probabilities add up
to the sum, not to 1. The bias is +5e-4 to +8e-4 at the default 1024 entries on trained logits. It vanishes when the address
is as fine as the grid the sums live on, so the inverse table has

    address bits = ceil(log2(classes + 1)) + F,   F = the smallest number of fraction bits of exp_table_t, accum_t and
                                                  inv_table_t, at most 16 address bits

entries: 2^14 = 16384 for ten classes and 2^13 = 8192 for five with the default types (10 fraction bits). The exp table keeps
its size. An explicit ``TableSize`` (not the default 1024) sets both tables, ``InvTableSize`` sets the inverse one, an
explicit ``inv_inp`` type leaves the sizes as they are; a project that is not trained, and ``SoftmaxTables: 'stock'``,
are hls4ml's.
Measured on the generated C++: the mean of sum(p) - 1 within 2.2e-5 on logits of one dominant class (+4 to +10 over noise).
"""

import re
from math import ceil, log2

import numpy as np
import pytest
from trainable_softmax_utils import softmax_project
from trainable_utils import compiler

MARGINS = (4, 6, 8, 10)
WIDE = 'fixed<24,8,AP_RND,AP_SAT>'  # 16 fraction bits
SAMPLES = 10000


def _sizes(tmp_path, hls_model):
    """(exp_table_size, inv_table_size) of the generated configuration, and the type that addresses the inverse table."""
    hls_model.write()
    firmware = tmp_path / 'prj' / 'firmware'
    text = (firmware / 'parameters.h').read_text()
    sizes = tuple(
        int(re.search(rf'static const unsigned {key} = (\d+);', text).group(1))
        for key in ('exp_table_size', 'inv_table_size')
    )
    precision = hls_model.graph['probs'].get_attr('inv_inp_t').precision
    return sizes, precision


def _expected_entries(classes, fraction_bits=10):
    return 2 ** min(16, ceil(log2(classes + 1)) + fraction_bits)


def _logits(classes, margin=None, seed=5):
    """Logits on the 2^-6 grid of fixed<16,6>: normal noise of sd 2.5, and one random class raised by ``margin``."""
    rng = np.random.default_rng(seed + classes)
    z = rng.normal(0, 2.5, (SAMPLES, classes))
    if margin is not None:
        z[np.arange(SAMPLES), rng.integers(0, classes, SAMPLES)] += margin
    return np.clip(np.round(z * 64) / 64, -32, 31.984375)


@pytest.mark.parametrize('classes', [1, 2, 3, 5, 7, 8, 10, 15, 16, 31])
def test_the_inverse_table_has_as_many_entries_as_the_address_the_sums_need(tmp_path, classes):
    (exp_size, inv_size), precision = _sizes(tmp_path, softmax_project(tmp_path, 'fixed<16,6>', classes=classes))
    assert exp_size == 1024 and inv_size == _expected_entries(classes)
    assert precision.width == int(log2(inv_size)) and precision.integer == ceil(log2(classes + 1))


@pytest.mark.parametrize('classes, entries', [(10, 16384), (5, 8192)])
def test_ten_classes_get_16384_entries_and_five_get_8192(tmp_path, classes, entries):
    (_, inv_size), _ = _sizes(tmp_path, softmax_project(tmp_path, 'fixed<16,6>', classes=classes))
    assert inv_size == entries


def test_many_classes_are_capped_at_16_address_bits(tmp_path):
    """100 classes need 7 + 10 = 17 bits: capped at 16, 65536 entries."""
    (exp_size, inv_size), precision = _sizes(tmp_path, softmax_project(tmp_path, 'fixed<16,6>', classes=100))
    assert (exp_size, inv_size, precision.width) == (1024, 65536, 16)


@pytest.mark.parametrize(
    'edits, fraction_bits',
    [
        ({'accum': WIDE}, 10),  # the exponentials stay on the 2^-10 grid
        ({'exp_table': WIDE}, 10),  # accum_t keeps 10
        ({'inv_table': WIDE}, 10),
        ({'exp_table': WIDE, 'accum': WIDE}, 10),  # the inverse entries keep 10
        ({'exp_table': WIDE, 'accum': WIDE, 'inv_table': WIDE}, 16),  # all three: 16 fraction bits
        ({'exp_table': 'fixed<14,8,AP_RND,AP_SAT>'}, 6),  # a narrower one lowers the rule
    ],
    ids=['accum', 'exp', 'inv', 'exp+accum', 'all three', 'narrower exp'],
)
def test_the_rule_reads_the_smallest_number_of_fraction_bits(tmp_path, edits, fraction_bits):
    model = softmax_project(tmp_path, 'fixed<16,6>', classes=10, probs={'Precision': edits})
    (_, inv_size), _ = _sizes(tmp_path, model)
    assert inv_size == _expected_entries(10, fraction_bits)


def test_widening_all_three_types_hits_the_cap(tmp_path):
    """4 + 16 = 20 address bits would be a million entries; the cap is 16 bits."""
    edits = {'exp_table': WIDE, 'accum': WIDE, 'inv_table': WIDE}
    (_, inv_size), precision = _sizes(
        tmp_path, softmax_project(tmp_path, 'fixed<16,6>', classes=10, probs={'Precision': edits})
    )
    assert inv_size == 65536 and precision.width == 16 and ceil(log2(10 + 1)) + 16 > 16


@pytest.mark.parametrize(
    'probs, expected',
    [
        ({'TableSize': 4096}, (4096, 4096)),  # an explicit TableSize sets both tables, as in hls4ml
        ({'TableSize': 2048}, (2048, 2048)),
        ({'InvTableSize': 2048}, (1024, 2048)),  # the inverse table alone
        ({'InvTableSize': 1024}, (1024, 1024)),  # the way to ask for hls4ml's size
        ({'TableSize': 4096, 'InvTableSize': 8192}, (4096, 8192)),
        ({'InvTableSize': 100000}, (1024, 100000)),  # beyond the cap: the user's size wins
    ],
)
def test_an_explicit_size_always_wins(tmp_path, probs, expected):
    sizes, precision = _sizes(tmp_path, softmax_project(tmp_path, 'fixed<16,6>', classes=10, probs=probs))
    assert sizes == expected
    assert precision.width == ceil(log2(expected[1]))  # the address is as wide as the table the user asked for


def test_a_type_given_for_the_sum_leaves_the_sizes_as_they_are(tmp_path):
    probs = {'Precision': {'inv_inp': 'fixed<18,5,RND,SAT>'}}
    sizes, precision = _sizes(tmp_path, softmax_project(tmp_path, 'fixed<16,6>', classes=10, probs=probs))
    assert sizes == (1024, 1024) and str(precision) == 'fixed<18,5,RND,SAT,0>'


@pytest.mark.parametrize(
    'keys', [{'model_keys': {'SoftmaxTables': 'stock'}}, {'probs': {'SoftmaxTables': 'stock'}}], ids=['model', 'layer']
)
def test_the_stock_key_keeps_hls4mls_sizes(tmp_path, keys):
    sizes, _ = _sizes(tmp_path, softmax_project(tmp_path, 'fixed<16,6>', classes=10, **keys))
    assert sizes == (1024, 1024)


def test_a_project_that_is_not_trained_keeps_hls4mls_sizes(tmp_path):
    sizes, _ = _sizes(tmp_path, softmax_project(tmp_path, 'fixed<16,6>', trainable=False, classes=10))
    assert sizes == (1024, 1024)


def _mean_excess(tmp_path, classes, margin, **keys):
    compiler()
    model = softmax_project(tmp_path, 'fixed<16,6>', 'io_parallel', classes=classes, **keys)
    model.compile()
    z = _logits(classes, margin)
    return float((model.predict(z).reshape(z.shape).sum(axis=1) - 1).mean())


@pytest.mark.parametrize('classes', [10, 5])
@pytest.mark.parametrize('margin', [None, *MARGINS])
def test_the_probabilities_add_up_to_one_on_peaked_logits(tmp_path, classes, margin):
    """The mean of sum(p) - 1 for the default sizes, from unpeaked logits to a dominant class (the rule's entries: 16384 for
    ten classes, 8192 for five): at most 2.2e-5 measured (1.9e-5 for ten classes), +6e-4 to +8e-4 with 1024 entries."""
    assert abs(_mean_excess(tmp_path, classes, margin)) <= 2.5e-5


def test_the_old_default_size_leaves_the_bias_on_peaked_logits(tmp_path):
    """The reason for the rule: the inverse table of 1024 entries, asked for with InvTableSize, leaves +5e-4 or more."""
    assert _mean_excess(tmp_path, 10, 8, probs={'InvTableSize': 1024}) > 3e-4
