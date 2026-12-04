"""The merges with two inputs of the same size (templates/trainable/autograd/merge_backprop*.h, concatenate_backprop*.h).

Add sends the gradient to both inputs; Subtract, Multiply, Average, Maximum, Minimum, Dot and Concatenate have kernels of
their own. Maximum and Minimum send the whole gradient to the input that was chosen, to the first one on a tie (Keras'
rule)."""

from math import prod

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, register


def _two_inputs_of_one_size(layer, what):
    if len(layer.inputs) != 2:
        raise UnsupportedLayer(f'{what} with {len(layer.inputs)} inputs (the kernel has two)')
    sizes = [layer.get_input_variable(name).size() for name in layer.inputs]
    if sizes[0] != sizes[1]:
        raise UnsupportedLayer(f'{what} of tensors of different sizes {sizes} (broadcasting has no backward kernel)')


class _MergeKind(BackwardKind):
    """A merge of two inputs: ``grad_in(layer, i)`` is the gradient of input i, ``saved`` the forward inputs it reads."""

    reads_inputs = False

    def check(self, layer):
        _two_inputs_of_one_size(layer, self.name)

    def saved_inputs(self, layer):
        return (0, 1) if self.reads_inputs else ()

    def backward_call(self, layer, context):
        walk = context.walk
        first, second = (walk.grad_in(layer, i) or walk.none for i in range(2))
        arguments = [walk.grad_out(layer), first, second]
        if self.reads_inputs:
            arguments += [context.saved(layer, 0), context.saved(layer, 1)]
        return [f'nnet::{self.name}_backpass{context.suffix}<train_config{layer.index}>({", ".join(arguments)});']


@register
class AddKind(BackwardKind):
    name = 'add'
    classes = ('Merge',)
    includes = ('autograd/add_backprop.h',)
    stream_includes = ('autograd/add_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('op') == 'add'

    def check(self, layer):
        if len(layer.inputs) != 2:
            raise UnsupportedLayer(f'Add with {len(layer.inputs)} inputs (the kernel has two)')

    def saved_inputs(self, layer):
        return ()  # the gradient does not depend on the forward values

    def backward_call(self, layer, context):
        walk = context.walk
        first, second = (walk.grad_in(layer, i) or walk.none for i in range(2))
        arguments = f'{walk.grad_out(layer)}, {first}, {second}'
        return [f'nnet::add_backpass{context.suffix}<train_config{layer.index}>({arguments});']


class _ElementwiseMergeKind(_MergeKind):
    classes = ('Merge',)
    includes = ('autograd/merge_backprop.h',)
    stream_includes = ('autograd/merge_backprop_stream.h',)

    def matches(self, layer):
        return layer.get_attr('op') == self.name


@register
class SubtractKind(_ElementwiseMergeKind):
    name = 'subtract'


@register
class AverageKind(_ElementwiseMergeKind):
    name = 'average'


@register
class MultiplyKind(_ElementwiseMergeKind):
    name = 'multiply'
    reads_inputs = True


@register
class MaximumKind(_ElementwiseMergeKind):
    """The gradient goes to the first input where it was the larger or equal one, to the second where it was smaller."""

    name = 'maximum'
    reads_inputs = True


@register
class MinimumKind(_ElementwiseMergeKind):
    """The gradient goes to the first input where it was the smaller or equal one, to the second where it was larger."""

    name = 'minimum'
    reads_inputs = True


@register
class DotKind(_MergeKind):
    """Dot of two flat tensors (hls4ml has no other): the gradient of each input is the gradient of the one output times the
    other input."""

    name = 'dot1d'
    classes = ('Dot',)
    includes = ('autograd/merge_backprop.h',)
    stream_includes = ('autograd/merge_backprop_stream.h',)
    reads_inputs = True

    def matches(self, layer):
        return layer.get_attr('op') == 'dot1d'


@register
class ConcatenateKind(_MergeKind):
    """Concatenate of two tensors along any axis: the gradient is cut where the inputs were joined."""

    name = 'concatenate'
    classes = ('Concatenate',)
    includes = ('autograd/concatenate_backprop.h',)
    stream_includes = ('autograd/concatenate_backprop_stream.h',)

    def check(self, layer):
        if len(layer.inputs) != 2:
            raise UnsupportedLayer(f'Concatenate with {len(layer.inputs)} inputs (the kernel has two)')

    def config_members(self, layer, context):
        """The shapes split at the axis (hls4ml's Concatenate.initialize numbers it from 1 without the batch axis)."""
        first, second = (list(layer.get_input_variable(name).shape) for name in layer.inputs)
        axis = layer.get_attr('axis')
        axis = (axis - 1 if axis > 0 else axis) % len(first)
        return [
            f'static const int cat_outer = {prod(first[:axis])};',
            f'static const int cat_inner = {prod(first[axis + 1 :])};',
            f'static const int cat_a = {first[axis]};',
            f'static const int cat_b = {second[axis]};',
        ]
