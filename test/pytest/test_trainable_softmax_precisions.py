"""The precisions of the softmax tables, ``LayerName.<softmax>.Precision.exp_table``, ``inv_table`` and ``inv_inp``, apply
in a trainable project. In hls4ml they are ignored (only ``accum`` applies): the defaults ``fixed<18,8,RND,SAT>`` stay. A
project that is not trained is converted as hls4ml does."""

import pytest
from trainable_softmax_utils import softmax_project

PRECISIONS = {'exp_table': 'fixed<28,2,RND,SAT>', 'inv_table': 'fixed<26,3,RND,SAT>', 'inv_inp': 'fixed<24,4,RND,SAT>'}
DEFAULT = 'fixed<18,8,RND,SAT,0>'


def _types(hls_model):
    node = hls_model.graph['probs']
    return {key: str(node.get_attr(f'{key}_t').precision) for key in PRECISIONS}


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_the_table_precisions_apply_in_a_trainable_project(tmp_path, io_type):
    hls_model = softmax_project(tmp_path, 'fixed<24,4,RND,SAT>', io_type, probs={'Precision': dict(PRECISIONS)})
    assert _types(hls_model) == {
        'exp_table': 'fixed<28,2,RND,SAT,0>',
        'inv_table': 'fixed<26,3,RND,SAT,0>',
        'inv_inp': 'fixed<24,4,RND,SAT,0>',
    }
    hls_model.write()
    defines = (tmp_path / 'prj' / 'firmware' / 'defines.h').read_text()
    for name, definition in (
        ('exp_table', 'ap_fixed<28,2,AP_RND,AP_SAT,0>'),
        ('inv_table', 'ap_fixed<26,3,AP_RND,AP_SAT,0>'),
    ):
        assert f'typedef {definition} probs_{name}_t;' in defines


def test_the_defaults_stay_where_nothing_is_set(tmp_path):
    """The tables keep hls4ml's types; the sum of the exponentials is unsigned and as large as the classes need (see
    test_trainable_softmax_bias.py), or hls4ml's with ``SoftmaxTables: 'stock'``."""
    types = _types(softmax_project(tmp_path / 'default', 'fixed<24,4,RND,SAT>'))
    assert (types['exp_table'], types['inv_table'], types['inv_inp']) == (DEFAULT, DEFAULT, 'ufixed<12,2,RND_CONV,SAT,0>')
    stock = _types(softmax_project(tmp_path / 'stock', 'fixed<24,4,RND,SAT>', model_keys={'SoftmaxTables': 'stock'}))
    assert set(stock.values()) == {DEFAULT}


def test_a_project_that_is_not_trained_is_converted_as_hls4ml_does(tmp_path):
    hls_model = softmax_project(tmp_path, 'fixed<24,4,RND,SAT>', trainable=False, probs={'Precision': dict(PRECISIONS)})
    assert set(_types(hls_model).values()) == {DEFAULT}
