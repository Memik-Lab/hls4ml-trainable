"""Backward kinds: which backward kernel serves which layer.

Every layer type with a backward kernel registers a ``BackwardKind`` from its own module in
``hls4ml/trainable/layers/``; adding a layer adds a file and edits no shared one. A kind says which hls4ml layers
it serves (``classes`` and ``matches``), whether the gradient passes through it unchanged (``identity``) or it
needs none (``terminal``, the model input). A kind adds members to the training config struct of its layers with
``config_members``; later features add the call of its kernel.
"""

KINDS = []


class UnsupportedLayer(NotImplementedError):
    """A layer of a served type that the backward kernel cannot handle (a setting it does not support)."""


# feature row that adds the backward kernel of a layer type, for the error message of a layer without one
KERNEL_ROWS = {
    'Conv1D': 'CONV1D-BWD-P',
    'Conv2D': 'CONV2D-BWD-P',
    'MaxPooling2D': 'MAXPOOL2D-BWD-P',
    'Pooling2D': 'MAXPOOL2D-BWD-P and AVGPOOL2D-BWD-P',
    'AveragePooling2D': 'AVGPOOL2D-BWD-P',
    'Pooling1D': 'POOL1D-BWD-P',
    'GlobalPooling1D': 'GAP1D-BWD-P and GMP1D-BWD-P',
    'GlobalPooling2D': 'GAP2D-BWD-P',
    'BatchNormalization': 'BN-BWD-P',
    'LayerNormalization': 'LN-BWD-P',
    'Merge': 'ADD-BWD-P, MERGE-OTHER-BWD-P and MAXMIN-BWD-P',
    'Concatenate': 'MERGE-OTHER-BWD-P',
    'Dot': 'MERGE-OTHER-BWD-P',
    'GRU': 'GRU-BWD-P',
    'LSTM': 'LSTM-BWD-P',
    'SimpleRNN': 'SIMPLERNN-BWD-P',
    'Bidirectional': 'BIDIR-BWD-P (io_parallel only)',
    'MultiHeadAttention': 'MHA-BWD-P',
    'Softmax': 'SOFTMAX-BWD-P, which covers only the output softmax of a cross-entropy loss',
    'ZeroPadding2D': 'ZEROPAD-BWD-P',
    'ZeroPadding1D': 'ZEROPAD-BWD-P (its 1D variant is in the kernel of DWCONV1D-BWD-S)',
    'Resize': 'UPSAMPLE-BWD-P',
    'Cropping1D': 'CROP1D-BWD-P',
    'Cropping2D': 'CROP2D-BWD-P',
    'Transpose': 'PERMUTE-BWD-P',
    'PReLU': 'ACT-EXTRA-BWD-P',
    'ParametrizedActivation': 'ACT-EXTRA-BWD-P (ELU, LeakyReLU, ThresholdedReLU)',
    'HardActivation': 'ACT-EXTRA-BWD-P',
    'Embedding': 'EMBED-BWD-P',
    'Conv1DTranspose': 'CONVT-BWD-P',
    'Conv2DTranspose': 'CONVT-BWD-P',
    'EinsumDense': 'EINSUM-BWD-P',
    'DepthwiseConv2D': 'DWCONV2D-BWD-P',
    'SeparableConv2D': 'SEPCONV2D-BWD-P',
}


class BackwardKind:
    """Base class of the kinds. Subclasses set ``name`` and ``classes`` and may override ``matches``."""

    name = None
    classes = ()  # hls4ml layer class names (layer.class_name)
    identity = False  # the gradient passes through unchanged and no kernel is called
    terminal = False  # needs no backward at all (the model input)
    includes = ()  # headers of the kernel, relative to firmware/, that the generated top function includes (io_parallel)
    stream_includes = ()  # the same for io_stream (the headers of the stream twin)

    def matches(self, layer):
        return True

    def config_members(self, layer, context):
        """Extra C++ members of the layer's training config struct (a list of lines), on top of the common ones."""
        return []

    def check(self, layer):
        """Raise UnsupportedLayer for a layer of a served type whose settings the kernel does not support."""

    def saved_inputs(self, layer):
        """Which inputs of the layer its backward kernel needs from the forward pass of the same sample (indices)."""
        return (0,)

    def saved_outputs(self, layer):
        """Which outputs of the layer its backward kernel needs from the forward pass of the same sample (indices)."""
        return ()

    def backward_call(self, layer, context):
        """The C++ statements (a list of lines) that run the backward kernel of the layer in the top function.

        ``context.walk`` names the gradients (arrays in io_parallel, streams in io_stream): ``grad_out(layer)`` is the one
        it reads, ``grad_in(layer, i)`` the one for input i (None when none is needed: pass ``walk.none``);
        ``context.saved(layer, i)`` is the flat array holding input i of the forward pass and
        ``context.saved_output(layer, i)`` the one holding output i (a kind lists them in ``saved_inputs`` and
        ``saved_outputs``); ``context.suffix`` is
        '_stream' for io_stream (the twin of a kernel has that suffix); ``apply_update`` and ``hyper`` are the arguments
        of the step.
        """
        raise NotImplementedError(f'the backward kind {self.name!r} does not say how its kernel is called')

    def serves(self, layer):
        return layer.class_name in self.classes and self.matches(layer)


# Strategies of upstream's backends under which the forward pass does not read the weight arrays the way the kernels train
# them: a weight that the backward pass updates would never reach the forward pass (or would be read in another layout).
UNTRAINABLE_STRATEGIES = {
    'resource_unrolled': 'the unrolled resource strategy generates the code of the layer with its weights written into it',
    'distributed_arithmetic': 'the distributed arithmetic strategy turns the weights into constants of the generated logic',
    'fused': 'the fused strategy of the Vitis backend folds the activation into the layer and re-lays its weights out',
}


def check_strategy(layer):
    """Raise UnsupportedLayer for a layer whose strategy does not read its weight arrays as the kernels train them."""
    strategy = str(layer.get_attr('strategy', 'latency')).lower()
    if strategy in UNTRAINABLE_STRATEGIES:
        raise UnsupportedLayer(
            f'{UNTRAINABLE_STRATEGIES[strategy]}, so a trained weight would not reach the forward pass; '
            'use the latency or the resource strategy'
        )


def bias_members(layer):
    """The config member for a layer without a bias (use_bias=False): its bias is a zero that must not be trained."""
    return [] if layer.get_attr('use_bias', True) else ['static const bool has_bias = false;']


def register(kind_class):
    """Register a kind (usable as a decorator); names are unique."""
    kind = kind_class()
    if not kind.name:
        raise ValueError(f'{kind_class.__name__} has no name')
    if any(known.name == kind.name for known in KINDS):
        raise ValueError(f'a backward kind named {kind.name!r} is already registered')
    KINDS.append(kind)
    return kind_class


def kind_of(layer):
    """The kind serving a layer, or None when there is no backward kernel for it."""
    for kind in KINDS:
        if kind.serves(layer):
            return kind
    return None


def missing_kernel_hint(class_name):
    row = KERNEL_ROWS.get(class_name)
    if row:
        return f'{class_name} has no backward kernel yet (feature row {row})'
    return f'{class_name} has no backward kernel'
