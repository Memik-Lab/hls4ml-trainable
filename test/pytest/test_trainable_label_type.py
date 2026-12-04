"""Labels are held in a type of their own, not in the type of the output: a label 1 cast into an output type of one
integer bit (``fixed<10,1>``, range [-1, 1)) wrapped to -1 and the loss was that of the wrong label."""

import keras
import numpy as np
import pytest
from trainable_utils import convert, run_cpp_in_project, training_driver

from hls4ml.trainable import config as tcfg


def _loss(tmp_path, output_type, label, io_type='io_parallel', gradient_type=None):
    """The loss the firmware reports for the prediction 0.5 and the label."""
    inp = keras.Input((1,), name='x')
    model = keras.Model(inp, keras.layers.Dense(1, name='out')(inp))
    model.get_layer('out').set_weights([np.array([[0.5]]), np.zeros(1)])
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=1, default_precision='fixed<32,12>')
    config['LayerName']['out']['Precision']['result'] = output_type
    if gradient_type:
        config['LayerName']['out']['Precision']['grad'] = gradient_type
    hls_model = convert(model, config, tmp_path / 'prj', io_type=io_type)
    hls_model.write()
    source = training_driver(hls_model, [[1.0]], [[label]], [(0, False)], 1)
    text = run_cpp_in_project(tmp_path / 'prj' / 'firmware', tmp_path, source)
    return float(next(line.split()[1] for line in text.splitlines() if line.startswith('loss ')))


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('label', [1.0, -1.0, 0.25, 3.0, -2.0])
def test_a_label_outside_the_output_type_is_still_the_label(tmp_path, label, io_type):
    """The mean squared error of 0.5 against the label, with an output type that holds neither 1 nor 3."""
    assert _loss(tmp_path, 'fixed<10,1>', label, io_type) == pytest.approx((0.5 - label) ** 2, abs=2.0**-8)


def test_a_label_beyond_every_type_saturates_instead_of_wrapping(tmp_path):
    """The loss gradient type holds labels up to its range (here ``fixed<16,4>``: to 8); beyond it a label saturates."""
    loss = _loss(tmp_path, 'fixed<10,1>', 100.0, gradient_type='fixed<16,4>')
    assert loss == pytest.approx((0.5 - (8 - 2.0**-12)) ** 2, rel=0.05)


def test_the_label_keeps_the_fraction_bits_of_the_output(tmp_path):
    """Labels are rounded to the output's grid as before: the type only gains integer bits."""
    assert _loss(tmp_path, 'fixed<10,2>', 0.3) == pytest.approx((0.5 - 0.296875) ** 2, abs=1e-6)  # 0.3 truncated to 2^-8
