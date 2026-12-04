"""Layers that need no kernel: the input, and shape changes (Reshape, Repack) that leave the gradient as it is."""

from hls4ml.trainable.kinds import BackwardKind, register


@register
class InputKind(BackwardKind):
    name = 'input'
    classes = ('Input',)
    terminal = True


@register
class ReshapeKind(BackwardKind):
    name = 'reshape'
    classes = ('Reshape',)
    identity = True


@register
class RepackKind(BackwardKind):
    """The Repack layer that upstream inserts in io_stream where the packet shape changes: the same values, other packets."""

    name = 'repack'
    classes = ('Repack',)
    identity = True


@register
class CloneKind(BackwardKind):
    """The Clone layer that upstream inserts in io_stream where a tensor feeds two layers: both outputs are the input."""

    name = 'clone'
    classes = ('Clone',)
    identity = True
