"""Checks of a trainable model that need the graph, made by the writer before it writes any file."""

import math
from dataclasses import dataclass

from hls4ml.trainable.config import ConfigError
from hls4ml.trainable.loss_calls import LOSS_CALLS, LOSS_LABELS, LOSS_OUTPUT, LOSS_ROWS
from hls4ml.trainable.quantized import HIDDEN_CLASSES, binary_or_ternary, hidden_copies


@dataclass
class LossEndpoint:
    layer: object  # the model's output layer
    loss: str
    fused_softmax: bool  # the loss is computed on the softmax output and fused with its gradient
    logits_layer: object  # the layer feeding the softmax (or the sigmoid) when fused, else None
    size: int  # number of output elements
    fused_sigmoid: bool = False  # the loss is computed on the sigmoid output and fused with its gradient

    @property
    def sparse_labels(self):
        """The label is the index of the class (one number per sample), not one value per output."""
        return LOSS_LABELS.get(self.loss) == 'sparse'

    @property
    def n_truth(self):
        """Numbers in the label of one sample."""
        return 1 if self.sparse_labels else self.size

    @property
    def target(self):
        """The layer that receives the gradient of the loss: the one feeding the softmax or the sigmoid when it is fused."""
        fused = self.fused_softmax or self.fused_sigmoid
        return self.logits_layer if fused and self.logits_layer is not None else self.layer


def check_quantizers(model, training):
    """A binary or ternary layer is refused unless its weights are trained through a hidden copy (quantized.py) or the layer
    is frozen, in a layer whose backward kernels read a one-bit weight as -1 or 1 (``HIDDEN_CLASSES``)."""
    covered = {id(copy.variable.quantizer) for copies in hidden_copies(model, training).values() for copy in copies}
    for layer in model.get_layers():
        if layer.class_name == 'FixedPointQuantizer' and layer.attributes.get('SAT') != 'WRAP':
            raise NotImplementedError(
                f'layer {layer.name!r} is an HGQ2 quantizer that saturates (overflow mode {layer.attributes.get("SAT")}): '
                'its gradient is zero outside its range, which training has no rule for (the quantizers that wrap are '
                'trained)'
            )
        for name, value in layer.attributes.items():
            if not (name.endswith('_quantizer') and binary_or_ternary(value)) or id(value) in covered:
                continue
            if not layer.get_attr('trainable') and layer.class_name in HIDDEN_CLASSES:
                continue
            raise NotImplementedError(
                f'layer {layer.name!r} has a binary or ternary quantizer ({name}) that training has no rule for: it would '
                'update the quantized values and ignore the quantizer. Binary and ternary weights of Dense and convolution '
                "layers are trained (QKeras binary and ternary with alpha 1 or None, hls4ml's BinaryDense and TernaryDense)"
            )


def check_weights(model):
    """The firmware updates the weights in place, in the arrays upstream's firmware declares: refuse the other kinds."""
    for layer in model.get_layers():
        for weight in layer.get_weights():
            if getattr(weight, 'storage', '').lower() == 'bram':
                raise NotImplementedError(
                    f'layer {layer.name!r} keeps {weight.name} in BRAM (a port of the top function): the training '
                    'firmware updates weights in place and does not support BRAM-stored weights'
                )
            if weight.weight_class != 'WeightVariable':
                raise NotImplementedError(
                    f'layer {layer.name!r} has {weight.weight_class} weights ({weight.name}): the training firmware '
                    'updates dense weights in place and does not support compressed or exponent weights'
                )


# hls4ml's softmax reads exp and 1/x tables indexed by the top bits of the type of its input: one table bin spans
# 2^(integer bits - index bits). Wider than 2^-4 and the probabilities are mostly one bin (with the wide default type of a
# Dense layer, <99,35>, a single one: the softmax is constant and nothing can be learned).
SOFTMAX_MAX_BIN_LOG2 = -4


def check_softmax_input(softmax, logits):
    if softmax.get_attr('implementation') == 'argmax':
        return
    precision = logits.get_output_variable().type.precision
    index_bits = math.ceil(math.log2(int(softmax.get_attr('table_size', 1024))))  # hls4ml stores a reduced size as text
    bin_log2 = precision.integer - index_bits
    if bin_log2 > SOFTMAX_MAX_BIN_LOG2:
        raise ConfigError(
            f'the softmax {softmax.name!r} indexes its tables by the top {index_bits} bits of the output of '
            f'{logits.name!r}, which is {precision}: a table bin spans 2^{bin_log2}, so the probabilities are nearly '
            f'constant. Set LayerName.{logits.name}.Precision.result to a narrow type such as fixed<18,4> (and raise the '
            'softmax table_size for accuracy)'
        )


def validate_model(model, training):
    """Return the LossEndpoint of a trainable model; raise ConfigError (NotImplementedError for weights it cannot train)."""
    check_quantizers(model, training)
    check_weights(model)
    layers = list(model.get_layers())
    producers = {out: layer for layer in layers for out in layer.outputs}
    if len(model.inputs) != 1:
        raise ConfigError(f'training supports a single input, the model has {len(model.inputs)}')
    if len(model.outputs) != 1:
        raise ConfigError(f'training supports a single output, the model has {len(model.outputs)}')
    if len(training.losses) != 1:
        raise ConfigError(f'one loss per output: the model has one output and Losses lists {len(training.losses)}')
    for layer in layers:
        if layer.class_name != 'Input' and layer.get_attr('training_types') is None:
            raise ConfigError(f'layer {layer.name!r} has no training_types: the trainable passes did not run on this model')
    output = producers[model.outputs[0]]
    loss = training.losses[0]
    is_softmax = output.class_name == 'Softmax'
    rule = LOSS_OUTPUT.get(loss, 'plain')
    is_sigmoid = output.class_name == 'Activation' and output.get_attr('activation') == 'sigmoid'
    if rule == 'softmax' and not is_softmax:
        raise ConfigError(f'{loss} needs a softmax output; {output.name!r} is a {output.class_name}')
    if rule == 'sigmoid' and not is_sigmoid:
        raise ConfigError(
            f'{loss} needs a sigmoid output; {output.name!r} is a {output.class_name} (for a model that outputs the '
            f'logits, use {loss}_from_logits)'
        )
    if rule == 'logits' and is_sigmoid:
        raise ConfigError(
            f'{loss} takes the logits, and {output.name!r} is a sigmoid: use {loss.removesuffix("_from_logits")}, which is '
            'fused with the sigmoid'
        )
    if rule in ('plain', 'logits') and is_softmax:
        raise ConfigError(
            f'{loss} on the softmax output {output.name!r} is not supported: the softmax is only fused with a cross-entropy '
            'loss (categorical_crossentropy) or kl_divergence'
        )
    logits = None
    if is_softmax or rule == 'sigmoid':
        sources = [producers[name] for name in output.inputs if name in producers]
        logits = sources[0] if len(sources) == 1 else None
        if logits is not None and is_softmax:
            check_softmax_input(output, logits)
    if loss not in LOSS_CALLS:
        raise NotImplementedError(f'the {loss} loss has no kernel yet (feature row {LOSS_ROWS.get(loss, "of that loss")})')
    return LossEndpoint(output, loss, is_softmax, logits, output.get_output_variable().size(), rule == 'sigmoid')
