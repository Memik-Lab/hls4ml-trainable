"""A trainable cross-entropy model with narrow logits converts and is written: hls4ml's pass that fits the softmax tables to
the width of the input (``fix_softmax_table_size``) stores the table size as text, and the check of the softmax input read
it as a number."""

import pytest
from trainable_softmax_utils import softmax_project


@pytest.mark.parametrize('logit_type', ['fixed<8,4>', 'fixed<9,5>', 'fixed<6,2>'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_a_trainable_softmax_with_logits_of_fewer_than_ten_bits_is_written(tmp_path, logit_type, io_type):
    hls_model = softmax_project(tmp_path, logit_type, io_type)
    hls_model.write()
    assert (tmp_path / 'prj' / 'firmware' / 'training' / 'trainable_top.h').exists()
