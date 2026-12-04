"""The gradient arrays of the backward walk: which array holds which gradient, and where a layer writes what it passes on.

``grad_out(layer)`` is the array of dL/d(output of the layer), in the layer's ``grad`` training type. A kernel step reads
it and writes dL/d(input i) into ``grad_in(layer, i)``: the array of the layer that produced that input. Layers that only
pass the gradient on (shape changes, frozen layers marked ``Backward: identity``) have no array of their own: the walk
looks through them to the layer that really produced the value (``source``). A layer with several consumers receives one
gradient from each, in an array of its own per consumer, and the sum of those is its ``grad_out`` (``fan_in``).
"""

import re


def array_name(layer, suffix=''):
    return 'grad_' + re.sub(r'\W', '_', layer.name.lower()) + suffix


class Walk:
    def __init__(self, model, plan, endpoint, stream=False):
        self.stream = stream  # io_stream: the gradients are streams of packets, not arrays
        self.layers = list(model.get_layers())
        self.producers = {output: layer for layer in self.layers for output in layer.outputs}
        self.needed = plan.needed
        self.steps = list(plan)  # from the output to the input
        self.kernel = {step.layer.name: step for step in plan if step.mode == 'kernel'}
        # the layer that receives the gradient of the loss
        self.target = endpoint.target
        self._consumers = {}
        for step in self.steps:
            if step.mode != 'kernel':
                continue
            for i in range(len(step.layer.inputs)):
                source = self.source(step.layer, i)
                if source.name in self.needed:
                    self._consumers.setdefault(source.name, []).append((step.layer, i))

    def producer(self, layer, i):
        return self.producers[layer.inputs[i]]

    def passes_through(self, layer):
        """The gradient crosses the layer unchanged and the layer has no array: not a kernel step, but on the path."""
        return layer.name in self.needed and layer.name not in self.kernel

    def source(self, layer, i):
        """The layer that produced input ``i`` of ``layer``, looking through the layers that only pass the gradient on."""
        source = self.producer(layer, i)
        while self.passes_through(source):
            if len(source.inputs) != 1:
                raise NotImplementedError(
                    f'layer {source.name!r} passes the gradient on but has {len(source.inputs)} inputs'
                )
            if source.get_output_variable().size() != self.producer(source, 0).get_output_variable().size():
                raise ValueError(f'layer {source.name!r} changes the size of the tensor: its gradient cannot pass unchanged')
            source = self.producer(source, 0)
        return source

    def consumers(self, layer):
        """The (layer, input index) pairs of the kernel steps that send a gradient to ``layer``."""
        return self._consumers.get(layer.name, [])

    def holders(self):
        """Layers that have a gradient array: the target of the loss and every layer that receives a gradient."""
        names = {self.target.name} | set(self._consumers)
        return [layer for layer in self.layers if layer.name in names]

    @property
    def none(self):
        """What a kernel is given where the gradient of the layer below is not needed."""
        return 'no_gradient' if self.stream else '(char *)0'

    def grad_out(self, layer):
        return array_name(layer)

    def grad_in(self, layer, i=0):
        """The array that ``layer``'s kernel writes dL/d(input i) into, or None when that gradient is not needed."""
        source = self.source(layer, i)
        if source.name not in self.needed:
            return None
        if len(self.consumers(source)) == 1:
            return self.grad_out(source)
        return array_name(source, '_from_' + re.sub(r'\W', '_', layer.name.lower()) + f'_{i}')

    def fan_in(self, layer):
        """The arrays whose sum is ``grad_out(layer)``: empty unless the layer has several consumers."""
        consumers = self.consumers(layer)
        if len(consumers) < 2:
            return []
        return [self.grad_in(consumer, i) for consumer, i in consumers]
