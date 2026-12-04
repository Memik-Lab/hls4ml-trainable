"""The forward softmax of a trainable project does not wrap for logits far apart. hls4ml holds ``x_max - x`` in
``ufixed<W-1,I-1>`` with truncation and wrap, so a difference of 2^(I-1) or more wraps to a small one: logits (4, 0, -4) at
``fixed<8,4>`` came out as (0.5, 0.009, 0.5). A project that is not trained keeps hls4ml's type."""

import numpy as np
import pytest
from trainable_softmax_utils import probabilities, softmax_project

CASES = [('fixed<8,4>', [4.0, 0.0, -4.0]), ('fixed<16,6>', [16.0, 0.0, -16.0])]


@pytest.mark.parametrize('logit_type, logits', CASES, ids=['8-bit', '16-bit'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_far_apart_logits_keep_their_order(tmp_path, logit_type, logits, io_type):
    out = probabilities(tmp_path, softmax_project(tmp_path, logit_type, io_type), logits)
    assert out[0] > 0.9, out  # the largest logit takes nearly everything
    assert out[2] <= out[1] < 0.1, out  # and the others keep their order


@pytest.mark.parametrize('logit_type, logits', CASES, ids=['8-bit', '16-bit'])
def test_logits_that_do_not_wrap_give_what_hls4ml_gives(tmp_path, logit_type, logits):
    """The saturating type is the old one wherever the old one did not wrap: logits a quarter as far apart, against the
    forward pass of the same model converted as hls4ml does (not trained)."""
    near = [value / 4.0 for value in logits]
    stock_tables = {'SoftmaxTables': 'stock'}  # only the type of x_max - x is under test
    project = softmax_project(tmp_path / 'trained', logit_type, model_keys=stock_tables)
    trained = probabilities(tmp_path / 'trained', project, near)
    stock = softmax_project(tmp_path / 'stock', logit_type, trainable=False)
    stock.compile()
    np.testing.assert_array_equal(trained, stock.predict(np.array([near])).reshape(-1))


def test_a_project_that_is_not_trained_keeps_hls4mls_type(tmp_path):
    hls_model = softmax_project(tmp_path, 'fixed<8,4>', trainable=False)
    assert 'typedef ap_ufixed<7, 3> inp_norm_t;' in hls_model.graph['probs'].get_attr('config_cpp')


def test_a_trainable_project_holds_the_distance_in_a_saturating_type(tmp_path):
    hls_model = softmax_project(tmp_path, 'fixed<8,4>')
    assert 'typedef ap_ufixed<7, 3, AP_TRN, AP_SAT> inp_norm_t;' in hls_model.graph['probs'].get_attr('config_cpp')
