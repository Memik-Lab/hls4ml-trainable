"""Helpers of the tests of quantized training: quantizers and weights without the libraries, and training runs that read the
weight arrays and their hidden copies."""

from types import SimpleNamespace

import numpy as np
from trainable_utils import run_cpp_in_project, training_driver

from hls4ml.model.quantizers import QKerasQuantizer

HIDDEN = '_hidden'  # the hidden copy of the weight array ``w2`` is ``w2_hidden`` (see docs/trainable/QUANTIZED-TRAINING.md)


def four_bits():
    """The object upstream makes for QKeras' ``quantized_bits(4, 0)``, with the library's function stood in by its rule:
    nearest (ties to even) on a grid of 2^-3, saturated to [-1, 0.875]. Its type is ``fixed<4,1>``, which truncates and
    wraps. The library tests check the rule against QKeras itself."""
    config = {'class_name': 'quantized_bits', 'config': {'bits': 4, 'integer': 0}}
    quantizer = QKerasQuantizer.__new__(QKerasQuantizer)
    quantizer.qkeras_config, quantizer.alpha, quantizer.bits = config, None, 4
    quantizer.hls_type = quantizer._get_type(config)
    quantizer.quantizer_fn = lambda data: SimpleNamespace(numpy=lambda: np.clip(np.round(data * 8) / 8, -1.0, 0.875))
    return quantizer


class ArrayWeights:
    """The weight reader of upstream's Keras 2 converter, from arrays in memory: {(layer, 'kernel' or 'bias'): array}."""

    def __init__(self, weights):
        self.weights = weights

    def get_weights_data(self, layer_name, var_name):
        return self.weights.get((layer_name, var_name))


def weight_name(hls_model, layer, which):
    """The array of the kernel (``which='kernel'``) or of the bias of a layer."""
    return hls_model.graph[layer].weights['weight' if which == 'kernel' else 'bias'].name


SATURATIONS = '_saturations'  # how many updates of the hidden copy of ``w2`` saturated: the counter ``w2_saturations``


def train_and_dump(tmp_path, hls_model, x, y, order, batch_size, hidden=(), counted=()):
    """Write the project, run ``train_step`` over ``order`` (a list of (sample, train)) and return (outputs per call,
    {array: values}). ``hidden`` lists the weight arrays whose hidden copies are read too and ``counted`` those whose
    saturation counters are read; both must be declared."""
    hls_model.write()
    project = tmp_path / 'prj'
    if hidden or counted:
        declared = (project / 'firmware' / 'training' / 'trainable_weights.h').read_text()
        wanted = [name + HIDDEN for name in hidden] + [name + SATURATIONS for name in counted]
        missing = [name for name in wanted if name not in declared]
        assert not missing, f'the generated code has no hidden copy: {missing}'
    source = training_driver(hls_model, x, y, order, batch_size)
    sizes = {variable.name: variable.data_length for variable in hls_model.get_weight_variables()}
    prints = ''.join(
        f'for (int i = 0; i < {sizes[name]}; i++) printf("{name}{HIDDEN} %.17g\\n", (double){name}{HIDDEN}[i]);\n'
        for name in hidden
    )
    prints += ''.join(f'printf("{name}{SATURATIONS} %u\\n", (unsigned){name}{SATURATIONS});\n' for name in counted)
    source = source[: source.rindex('}')] + prints + '}\n'
    values = {}
    for line in run_cpp_in_project(project / 'firmware', tmp_path, source).splitlines():
        name, value = line.split()
        values.setdefault(name, []).append(float(value))
    outputs = np.array(values.pop('out')).reshape(len(order), -1)
    return outputs, {name: np.array(array) for name, array in values.items()}
