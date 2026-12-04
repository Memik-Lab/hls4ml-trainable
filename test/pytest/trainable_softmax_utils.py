"""A softmax model for the tests of the softmax in a trainable project: Dense (identity kernel) and Softmax."""

import keras
import numpy as np
from trainable_utils import convert, run_cpp_in_project, training_driver

from hls4ml.trainable import config as tcfg


def softmax_project(
    tmp_path, logit_type, io_type='io_parallel', trainable=True, probs=None, logits=None, classes=3, model_keys=None
):
    """The ModelGraph of x -> Dense 'logits' (the identity, result type ``logit_type``) -> Softmax 'probs'; ``probs`` and
    ``logits`` are edits of the configuration of those layers, ``model_keys`` of the Model section."""
    inp = keras.Input((classes,), name='x')
    model = keras.Model(inp, keras.layers.Softmax(name='probs')(keras.layers.Dense(classes, name='logits')(inp)))
    model.get_layer('logits').set_weights([np.eye(classes), np.zeros(classes)])
    config = tcfg.config_from_keras_model(
        model,
        optimizer='SGD',
        loss='categorical_crossentropy',
        batch_size=1,
        default_precision='fixed<32,12>',
    )
    config['LayerName']['logits']['Precision']['result'] = logit_type
    config['Model'].update(model_keys or {})
    config['Model']['Trainable'] = trainable  # False: the same configuration, converted as hls4ml does
    config['LayerName']['probs'].update(probs or {})
    config['LayerName']['logits'].update(logits or {})
    return convert(model, config, tmp_path / 'prj', io_type=io_type)


def probabilities(tmp_path, hls_model, logits):
    """The output of the generated forward pass for the logits, which the identity layer passes on."""
    hls_model.write()
    source = training_driver(hls_model, [logits], [[1.0, 0.0, 0.0]], [(0, False)], 1)
    text = run_cpp_in_project(tmp_path / 'prj' / 'firmware', tmp_path, source)
    return np.array([float(line.split()[1]) for line in text.splitlines() if line.startswith('out ')])
