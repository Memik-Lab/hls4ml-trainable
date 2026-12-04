"""INF-WRITER-DEFINES: firmware/training/trainable_defines.h, the constants and types of a training run."""

import keras
import pytest
from trainable_utils import compiler, convert, fake_dense_kind, run_cpp  # noqa: F401

from hls4ml.trainable import config as tcfg

pytestmark = pytest.mark.usefixtures('fake_dense_kind')


def _build(softmax=False):
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    out = keras.layers.Dense(2, name='out')(hidden)
    return keras.Model(inp, keras.layers.Softmax(name='probs')(out) if softmax else out)


def _write(tmp_path, model, **kwargs):
    config = tcfg.config_from_keras_model(model, **kwargs)
    if kwargs.get('loss') == 'categorical_crossentropy':
        config['LayerName']['out']['Precision']['result'] = 'fixed<18,4,RND,SAT>'  # a softmax needs a narrow input type
    convert(model, config, tmp_path / 'prj').write()
    return tmp_path / 'prj' / 'firmware'


def _probe(tmp_path, firmware, body):
    src = '#include <cstdio>\n#include "training/trainable_defines.h"\nint main() {\n' + body + '\n}\n'
    return run_cpp(tmp_path, src, flags=['-I', str(firmware)])


def test_constants_follow_the_configuration(tmp_path):
    firmware = _write(
        tmp_path, _build(), optimizer={'name': 'SGD', 'learning_rate': 0.125}, loss='mse', batch_size=4, epochs=3, seed=7
    )
    out = _probe(
        tmp_path,
        firmware,
        'printf("%d %d %d %d %d %d\\n", TRAIN_N_INPUTS, TRAIN_N_OUTPUTS, TRAIN_BATCH_SIZE, TRAIN_BATCH_LOG2,'
        ' TRAIN_EPOCHS, TRAIN_SEED);\n'
        '#ifdef TRAIN_RULE_SGD\nprintf("sgd\\n");\n#endif\n#ifdef TRAIN_LOSS_MSE\nprintf("mse\\n");\n#endif',
    )
    assert out.split('\n')[:3] == ['4 2 4 2 3 7', 'sgd', 'mse']


def test_default_hyper_parameters_are_the_configured_ones(tmp_path):
    optimizer = {'name': 'Adam', 'learning_rate': 0.01, 'beta_1': 0.8, 'beta_2': 0.999, 'epsilon': 1e-6}
    firmware = _write(tmp_path, _build(), optimizer=optimizer, loss='mse', batch_size=2)
    out = _probe(
        tmp_path,
        firmware,
        'autograd::Hyper<opt_scalar_t> h = default_hyper();\n'
        'printf("%.9f %.9f %.9f %.9f\\n", (double)h.learning_rate, (double)h.beta_1, (double)h.beta_2, (double)h.epsilon);\n'
        'printf("%d %d\\n", (int)opt_scalar_t::width, (int)opt_scalar_t::iwidth);\n'
        '#ifdef TRAIN_RULE_ADAM\nprintf("adam\\n");\n#endif',
    )
    lr, b1, b2, eps = (float(v) for v in out.splitlines()[0].split())
    assert (lr, b1, b2) == (pytest.approx(0.01, abs=1e-9), pytest.approx(0.8, abs=1e-9), pytest.approx(0.999, abs=1e-9))
    assert eps == pytest.approx(1e-6, rel=1e-4)
    assert out.splitlines()[1] == '43 3' or out.splitlines()[1].endswith(' 3')
    assert out.splitlines()[2] == 'adam'


def test_training_types_are_defined_for_every_layer(tmp_path):
    def narrow(config):
        config['LayerName']['out']['Precision'] = {'grad': 'fixed<24,8>'}

    config = tcfg.config_from_keras_model(_build(), optimizer='SGD', loss='mse', batch_size=2)
    narrow(config)
    convert(_build(), config, tmp_path / 'prj').write()
    firmware = tmp_path / 'prj' / 'firmware'
    out = _probe(
        tmp_path,
        firmware,
        'printf("%d %d %d %d\\n", (int)hid_grad_t::width, (int)hid_grad_t::iwidth,'
        ' (int)out_grad_t::width, (int)out_grad_t::iwidth);\n'
        'printf("%d %d\\n", (int)out_grad_accum_t::width, (int)out_opt_m_t::width);',
    )
    assert out.splitlines()[0] == '48 16 24 8'


def test_cross_entropy_defines_its_loss_and_the_output_size(tmp_path):
    firmware = _write(tmp_path, _build(softmax=True), optimizer='SGD', loss='categorical_crossentropy', batch_size=2)
    out = _probe(tmp_path, firmware, '#ifdef TRAIN_LOSS_CCE\nprintf("cce\\n");\n#endif\nprintf("%d\\n", TRAIN_N_OUTPUTS);')
    assert out.split() == ['cce', '2']
