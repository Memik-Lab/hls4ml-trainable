"""INF-WRITER-PARAMS: firmware/training/trainable_parameters.h, one training config struct per layer on the gradient path."""

import keras
import pytest
from trainable_utils import compiler, convert, fake_dense_kind, run_cpp  # noqa: F401

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import kinds

pytestmark = pytest.mark.usefixtures('fake_dense_kind')


def _build():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


def _write(tmp_path, edit=None, **kwargs):
    """Write the project; return the firmware directory and the index of every layer."""
    model = _build()
    config = tcfg.config_from_keras_model(
        model, optimizer='SGD', loss='mse', batch_size=kwargs.pop('batch_size', 4), **kwargs
    )
    if edit:
        edit(config)
    hls_model = convert(model, config, tmp_path / 'prj')
    hls_model.write()
    return tmp_path / 'prj' / 'firmware', {layer.name: layer.index for layer in hls_model.get_layers()}


def _probe(tmp_path, firmware, body):
    src = (
        '#include <cstdio>\n#include <type_traits>\n#include "training/trainable_parameters.h"\nint main() {\n'
        + body
        + '\n}\n'
    )
    return run_cpp(tmp_path, src, flags=['-I', str(firmware)])


def _text(firmware):
    return (firmware / 'training' / 'trainable_parameters.h').read_text()


def test_the_struct_extends_the_forward_config(tmp_path):
    firmware, index = _write(tmp_path)
    dense, out = index['hid'], index['out']
    body = (
        f'printf("%d %d %d %d\\n", (int)train_config{dense}::n_in, (int)train_config{dense}::n_out,'
        f' (int)train_config{out}::n_in, (int)train_config{out}::n_out);\n'
        f'printf("%d\\n", (int)train_config{dense}::weight_t::width);'
    )
    lines = _probe(tmp_path, firmware, body).splitlines()
    assert lines[0] == '4 3 3 2'


def test_training_types_and_batch_constants_of_a_layer(tmp_path):
    def edit(config):
        config['LayerName']['out']['Precision'] = {'grad': 'fixed<24,8>', 'opt_m': 'fixed<30,10>'}

    firmware, index = _write(tmp_path, edit=edit, batch_size=8)
    out = index['out']
    body = (
        f'printf("%d %d\\n", (int)train_config{out}::grad_t::width, (int)train_config{out}::grad_t::iwidth);\n'
        f'printf("%d %d\\n", (int)train_config{out}::grad_accum_t::width, (int)train_config{out}::opt_m_t::width);\n'
        f'printf("%d %d\\n", (int)train_config{out}::batch_size, (int)train_config{out}::batch_log2);'
    )
    lines = _probe(tmp_path, firmware, body).splitlines()
    assert lines == ['24 8', '48 30', '8 3']


def test_the_input_gradient_has_the_type_of_the_layer_that_produces_it(tmp_path):
    def edit(config):
        config['LayerName']['hid']['Precision'] = {'grad': 'fixed<20,6>'}

    firmware, index = _write(tmp_path, edit=edit)
    dense, relu, out = index['hid'], index['hid_relu'], index['out']
    body = (
        f'printf("%d %d\\n", (int)train_config{dense}::needs_input_grad, (int)train_config{relu}::needs_input_grad);\n'
        f'printf("%d %d\\n", (int)train_config{relu}::in_grad_t::width, (int)train_config{out}::in_grad_t::width);'
    )
    lines = _probe(tmp_path, firmware, body).splitlines()
    # the first layer reads the model input: nothing to propagate; hid_relu receives hid's grad type, out the relu's
    assert lines == ['0 1', '20 48']


def test_the_struct_names_the_update_rule(tmp_path):
    firmware, index = _write(tmp_path)
    body = f'printf("%d\\n", (int)std::is_same<train_config{index["out"]}::rule_t, autograd::Sgd>::value);'
    assert _probe(tmp_path, firmware, body).splitlines() == ['1']


def test_frozen_layers_are_passed_through_but_not_updated(tmp_path):
    def edit(config):
        config['LayerName']['out']['Trainable'] = False

    firmware, index = _write(tmp_path, edit=edit)
    dense, out = index['hid'], index['out']
    body = f'printf("%d %d\\n", (int)train_config{dense}::trained, (int)train_config{out}::trained);'
    assert _probe(tmp_path, firmware, body).splitlines() == ['1 0']


def test_layers_off_the_gradient_path_get_no_struct(tmp_path):
    def edit(config):
        config['LayerName']['hid']['Trainable'] = False
        config['LayerName']['out']['Trainable'] = True

    firmware, index = _write(tmp_path, edit=edit)
    # nothing upstream of out is trained, so no gradient has to pass through hid or its activation: only out has a struct
    text = _text(firmware)
    assert f'struct train_config{index["hid"]} ' not in text
    assert f'struct train_config{index["out"]} ' in text


def test_a_kind_adds_members_to_its_struct(tmp_path):
    class Probe(kinds.BackwardKind):
        name = 'probe_dense'
        classes = ('Dense',)

        def backward_call(self, layer, context):
            return []

        def config_members(self, layer, context):
            return [f'static const int probe_value = {context.training.batch_size + 100};']

    saved = list(kinds.KINDS)
    kinds.KINDS.insert(0, Probe())
    try:
        firmware, index = _write(tmp_path, batch_size=2)
    finally:
        kinds.KINDS[:] = saved
    body = f'printf("%d\\n", (int)train_config{index["hid"]}::probe_value);'
    assert _probe(tmp_path, firmware, body).splitlines() == ['102']
