"""Sigmoid: its derivative is read from the saved output (autograd/sigmoid_backprop*.h).

The output sigmoid of a model trained with a binary cross-entropy (plain or focal, not from logits) is not a step of the
backward: the loss (losses/binary_crossentropy.h) is fused with it and writes the gradient for the layer that feeds the
sigmoid, so the sigmoid is an identity for the walk, like the output softmax of a categorical cross-entropy
(layers/softmax.py).
"""

from hls4ml.trainable.config import parse_training_config
from hls4ml.trainable.kinds import BackwardKind, register
from hls4ml.trainable.loss_calls import LOSS_OUTPUT


@register
class SigmoidOutputKind(BackwardKind):
    name = 'sigmoid_output'
    classes = ('Activation',)
    identity = True

    def matches(self, layer):
        if layer.get_attr('activation') != 'sigmoid' or not all(output in layer.model.outputs for output in layer.outputs):
            return False
        losses = parse_training_config(layer.model.config.config['HLSConfig']).losses
        return len(losses) == 1 and LOSS_OUTPUT.get(losses[0]) == 'sigmoid'


@register
class SigmoidKind(BackwardKind):
    name = 'sigmoid'
    classes = ('Activation',)
    includes = ('autograd/sigmoid_backprop.h',)
    stream_includes = ('autograd/sigmoid_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('activation') == 'sigmoid'

    def saved_inputs(self, layer):
        return ()  # dL/dx = g y (1 - y) from the output

    def saved_outputs(self, layer):
        return (0,)

    def backward_call(self, layer, context):
        walk = context.walk
        arguments = f'{walk.grad_out(layer)}, {walk.grad_in(layer)}, {context.saved_output(layer, 0)}'
        return [f'nnet::sigmoid_backpass{context.suffix}<train_config{layer.index}>({arguments});']
