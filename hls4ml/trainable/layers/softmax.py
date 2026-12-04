"""Softmax: the output softmax of a cross-entropy model needs no backward step.

The cross-entropy kernel (losses/categorical_crossentropy.h) writes the gradient for the logits, the input of the softmax,
so the gradient never has to cross the softmax and the layer is an identity for the backward walk. That is only true of
the softmax that feeds the loss: a softmax anywhere else has no kernel (its Jacobian is not the identity).
"""

from hls4ml.trainable.kinds import BackwardKind, register


@register
class SoftmaxKind(BackwardKind):
    name = 'softmax'
    classes = ('Softmax',)
    identity = True

    def matches(self, layer):
        return all(output in layer.model.outputs for output in layer.outputs)
