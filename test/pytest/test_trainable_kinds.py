"""INF-BACKWARD-KINDS: which backward kernel serves which layer, as a registry that each layer module fills."""

import keras
import pytest
from trainable_utils import convert

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import kinds


def _graph(tmp_path):
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='dense')(inp)
    flat = keras.layers.Reshape((3,), name='reshape')(hidden)
    model = keras.Model(inp, keras.layers.Dense(2, name='out')(flat))
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    return convert(model, config, tmp_path / 'prj')


@pytest.fixture
def clean_registry():
    saved = list(kinds.KINDS)
    yield
    kinds.KINDS[:] = saved


@pytest.fixture
def empty_registry():
    """No kinds at all, whatever the layer modules registered: for tests that look a layer up among their own kinds."""
    saved = list(kinds.KINDS)
    kinds.KINDS[:] = []
    yield
    kinds.KINDS[:] = saved


def test_lookup_by_class_and_by_predicate(empty_registry):
    @kinds.register
    class FakeRelu(kinds.BackwardKind):
        name = 'fake_relu'
        classes = ('Activation',)

        def matches(self, layer):
            return layer.get_attr('activation') == 'relu'

    class Node:
        class_name = 'Activation'

        def __init__(self, activation):
            self.activation = activation

        def get_attr(self, key, default=None):
            return self.activation if key == 'activation' else default

    assert kinds.kind_of(Node('relu')).name == 'fake_relu'
    assert kinds.kind_of(Node('tanh')) is None


def test_a_second_kind_with_the_same_name_is_refused(clean_registry):
    class A(kinds.BackwardKind):
        name = 'dup'
        classes = ('Dense',)

    kinds.register(A)
    with pytest.raises(ValueError, match='dup'):
        kinds.register(A)


def test_input_and_reshape_have_identity_or_terminal_kinds(tmp_path):
    layers = {layer.name: layer for layer in _graph(tmp_path).get_layers()}
    assert kinds.kind_of(layers['x']).terminal
    assert kinds.kind_of(layers['reshape']).identity


def test_layers_without_a_kernel_say_which_feature_row_adds_it():
    assert 'CONV2D-BWD-P' in kinds.missing_kernel_hint('Conv2D')
    assert 'BN-BWD-P' in kinds.missing_kernel_hint('BatchNormalization')
    assert 'no backward kernel' in kinds.missing_kernel_hint('SomethingNew')


def test_layer_modules_are_discovered_by_importing_the_package():
    from hls4ml.trainable import layers

    before = list(kinds.KINDS)
    layers.load_all()
    layers.load_all()
    assert kinds.KINDS == before, 'loading twice must not register twice'
