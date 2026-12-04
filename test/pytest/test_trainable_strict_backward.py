"""INF-STRICT-BACKWARD: a layer on the gradient path without a backward kernel is an error, not a silent pass-through."""

import keras
import pytest
from trainable_utils import convert

from hls4ml.trainable import backward, kinds
from hls4ml.trainable import config as tcfg


@pytest.fixture(autouse=True)
def only_these_kinds():
    """The tests do not depend on which real kernels exist: Dense and Activation get fake kinds."""
    saved = list(kinds.KINDS)

    class DenseKind(kinds.BackwardKind):
        name = 'fake_dense'
        classes = ('Dense',)

    class ReluKind(kinds.BackwardKind):
        name = 'fake_relu'
        classes = ('Activation',)

    kinds.KINDS[:] = [kind for kind in saved if kind.name in ('input', 'reshape')]
    kinds.register(DenseKind)
    kinds.register(ReluKind)
    yield
    kinds.KINDS[:] = saved


def _model():
    inp = keras.Input((8, 8, 1), name='x')
    conv = keras.layers.Conv2D(2, 3, activation='relu', name='conv')(inp)
    flat = keras.layers.Flatten(name='flat')(conv)
    return keras.Model(inp, keras.layers.Dense(3, name='dense')(flat))


def _model_with_conv_in_the_middle():
    inp = keras.Input((6,), name='x')
    first = keras.layers.Dense(64, name='first')(inp)
    image = keras.layers.Reshape((8, 8, 1), name='image')(first)
    conv = keras.layers.Conv2D(2, 3, name='conv')(image)
    flat = keras.layers.Flatten(name='flat')(conv)
    return keras.Model(inp, keras.layers.Dense(3, name='last')(flat))


MODEL = _model()
MIDDLE = _model_with_conv_in_the_middle()


def _graph(tmp_path, edit=None, model=MODEL, **kwargs):
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2, **kwargs)
    if edit:
        edit(config)
    return convert(model, config, tmp_path / 'prj')


def _names(plan):
    return [step.layer.name for step in plan]


def test_a_layer_without_a_kernel_on_the_path_is_an_error_that_says_what_to_do(tmp_path):
    with pytest.raises(backward.BackwardSupportError) as err:
        backward.plan_backward(_graph(tmp_path))
    message = str(err.value)
    assert 'conv' in message and 'CONV2D-BWD-P' in message
    assert 'Backward' in message and 'StrictBackward' in message, 'the message names the two ways out'


def test_a_frozen_prefix_needs_no_kernel(tmp_path):
    plan = backward.plan_backward(_graph(tmp_path, edit=lambda config: config['LayerName']['conv'].update(Trainable=False)))
    assert _names(plan) == ['dense'] and plan[0].mode == 'kernel'


def test_a_frozen_layer_in_the_middle_still_needs_a_kernel_for_the_gradient(tmp_path):
    graph = _graph(tmp_path, model=MIDDLE, edit=lambda config: config['LayerName']['conv'].update(Trainable=False))
    with pytest.raises(backward.BackwardSupportError, match='conv'):
        backward.plan_backward(graph)


def test_identity_override_on_a_frozen_layer_is_allowed_and_flagged(tmp_path):
    def freeze_conv_as_identity(config):
        config['LayerName']['conv'].update(Trainable=False, Backward='identity')

    plan = backward.plan_backward(_graph(tmp_path, model=MIDDLE, edit=freeze_conv_as_identity))
    assert [(step.layer.name, step.mode) for step in plan] == [
        ('last', 'kernel'),
        ('conv', 'override-identity'),
        ('first', 'kernel'),
    ], 'the plan runs from the output to the input; Flatten and Reshape need no kernel'


def test_identity_override_on_a_trainable_layer_is_refused(tmp_path):
    graph = _graph(tmp_path, edit=lambda config: config['LayerName']['conv'].update(Backward='identity'))
    with pytest.raises(backward.BackwardSupportError, match='trainable'):
        backward.plan_backward(graph)


def test_stop_ends_the_walk_there(tmp_path):
    def stop_at_flatten(config):
        config['LayerName']['flat'] = {'Backward': 'stop'}
        config['LayerName']['conv'].update(Trainable=False)

    assert _names(backward.plan_backward(_graph(tmp_path, edit=stop_at_flatten))) == ['dense']


def test_strict_backward_false_lets_a_frozen_layer_through_with_a_warning(tmp_path):
    def loosen(config):
        config['Model'].update(StrictBackward=False)
        config['LayerName']['conv'].update(Trainable=False)

    with pytest.warns(UserWarning, match='CONV2D-BWD-P'):
        plan = backward.plan_backward(_graph(tmp_path, model=MIDDLE, edit=loosen))
    assert {step.layer.name: step.mode for step in plan}['conv'] == 'unchecked-identity'


def test_a_trainable_layer_without_a_kernel_is_an_error_even_when_not_strict(tmp_path):
    graph = _graph(tmp_path, edit=lambda config: config['Model'].update(StrictBackward=False))
    with pytest.raises(backward.BackwardSupportError, match='conv'):
        backward.plan_backward(graph)


def test_unknown_backward_values_are_errors(tmp_path):
    graph = _graph(tmp_path, edit=lambda config: config['LayerName']['dense'].update(Backward='skip'))
    with pytest.raises(tcfg.ConfigError, match='Backward'):
        backward.plan_backward(graph)


def test_the_writer_checks_before_writing_anything(tmp_path):
    graph = _graph(tmp_path)
    with pytest.raises(backward.BackwardSupportError):
        graph.write()
    assert not (tmp_path / 'prj' / 'firmware').exists()
