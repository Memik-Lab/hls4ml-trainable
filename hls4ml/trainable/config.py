"""Configuration of on-device training.

The schema is hls4ml's own: the ``Model`` section of the config (and ``LayerName`` / ``LayerType``) with a few keys added,
named like the keys of Keras' optimizer configs:

    Model:
        Trainable: True              # False or absent: the project is exactly upstream's
        Optimizer: {name: 'Adam', learning_rate: 0.001, beta_1: 0.9, beta_2: 0.999, epsilon: 1e-07}
        Losses: ['mse']              # Keras names
        BatchSize: 4                 # power of two, fixed at compile time
        Epochs: 1                    # defaults of the run-time arguments of the test bench
        Seed: 0
        StrictBackward: True         # False lets layers without a backward kernel through, with a warning
        StaticStorage: 'auto'        # the arrays of a step static: by their size (training/trainable_top.h), True or False
        ForwardStyle: 'registered'   # io_parallel, the clock of the step: 'registered' (a register after each light layer),
                                     # 'pipelined' (the forward chain as one pipelined function, as inference) or 'chained'
        SoftmaxTables: 'unbiased'    # 'stock': the softmax tables as hls4ml has them (also per layer)
        HiddenBits: 16               # hidden copy of a quantized weight: fraction bits beyond the quantizer's
        HiddenIntegerBits: 2         # and integer bits beyond it; both also per layer
        ScaleExponents: [-8, 8]      # the powers of two a QKeras scale (alpha 'auto_po2', 'auto') can take
    LayerName:
        <layer>: {Trainable: False}  # freezes one layer
        <layer>: {Backward: 'identity'}  # frozen layer: the gradient passes unchanged ('stop' ends the walk)

Misspelled keys, unknown optimizer options, unsupported Keras options and rules the firmware does not implement (yet) are
errors.
"""

import difflib
from dataclasses import dataclass, field

# Keys of the Model section that upstream reads (hls4ml/model/graph.py) or writes (hls4ml/utils/config.py)
STOCK_MODEL_KEYS = {
    'Precision',
    'BramFactor',
    'ReuseFactor',
    'TargetCycles',
    'ConvImplementation',
    'Strategy',
    'Compression',
    'PipelineStyle',
    'PipelineInterval',
    'TraceOutput',  # written by config_from_keras_model
}
TRAINABLE_MODEL_KEYS = {
    'Trainable',
    'Optimizer',
    'Losses',
    'BatchSize',
    'Epochs',
    'Seed',
    'StrictBackward',
    'StaticStorage',
    'ForwardStyle',
}
FORWARD_STYLES = ('registered', 'pipelined', 'chained')
SOFTMAX_TABLES = ('unbiased', 'stock')  # Model.SoftmaxTables and LayerName.<softmax>.SoftmaxTables
TRAINABLE_MODEL_KEYS.add('SoftmaxTables')
# the hidden copy of a quantized weight array: bits beyond the quantizer's format (also per layer, LayerName.<layer>)
HIDDEN_DEFAULTS = {'HiddenBits': 16, 'HiddenIntegerBits': 2}
TRAINABLE_MODEL_KEYS |= set(HIDDEN_DEFAULTS)
# the powers of two the scale of a quantizer with a scale can take (docs/trainable/QUANTIZED-TRAINING.md, section 5)
SCALE_EXPONENTS_DEFAULT = (-8, 8)
TRAINABLE_MODEL_KEYS.add('ScaleExponents')

# name -> defaults of Keras 3; the keys are the keys of Keras' get_config() that the firmware supports
OPTIMIZERS = {
    'SGD': {'learning_rate': 0.01, 'momentum': 0.0, 'nesterov': False},
    'Adam': {'learning_rate': 0.001, 'beta_1': 0.9, 'beta_2': 0.999, 'epsilon': 1e-07},
    'RMSprop': {'learning_rate': 0.001, 'rho': 0.9, 'momentum': 0.0, 'epsilon': 1e-07},
    'Adadelta': {'learning_rate': 0.001, 'rho': 0.95, 'epsilon': 1e-07},
    'Adagrad': {'learning_rate': 0.001, 'initial_accumulator_value': 0.1, 'epsilon': 1e-07},
}
# the update rules of the firmware: a Keras optimizer (with its options) selects one, see rule_key
IMPLEMENTED_RULES = {'sgd', 'sgdm', 'adam', 'rmsprop', 'adadelta', 'adagrad'}
RULE_ROWS = {'sgdm': 'OPT-SGDM', 'rmsprop': 'OPT-RMSPROP', 'adadelta': 'OPT-ADADELTA', 'adagrad': 'OPT-ADAGRAD'}
_KEY_HINTS = {'beta1': 'beta_1', 'beta2': 'beta_2', 'lr': 'learning_rate', 'eps': 'epsilon'}

# Precision variables of the training types, set like upstream's weight, bias and result (Model.Precision, LayerType, ...):
#   grad       the gradient with respect to a layer's output
#   grad_accum accumulators of the per-sample weight and bias gradients over a batch
#   opt_m, opt_v  the optimizer's moment buffers
# Wide formats by default (the "exactness" tier); narrow ones are chosen per run.
TRAINING_PRECISION_VARS = ('grad', 'grad_accum', 'opt_m', 'opt_v')
DEFAULT_PRECISION = 'fixed<48,16,RND,SAT>'
# The second moment of Adam holds (1 - beta_2) g^2, which a 32-fractional-bit format loses below g ~ 1e-2 (at 1e-3 it is
# 4 quanta, below that zero and the update blows up): with the default precision opt_v gets 56 fractional bits, good down to
# g ~ 1e-6.
SECOND_MOMENT_PRECISION = 'fixed<72,16,RND,SAT>'

LOSS_ALIASES = {
    'mse': 'mse',
    'mean_squared_error': 'mse',
    'mae': 'mae',
    'mean_absolute_error': 'mae',
    'mape': 'mape',
    'mean_absolute_percentage_error': 'mape',
    'msle': 'msle',
    'mean_squared_logarithmic_error': 'msle',
    'kl_divergence': 'kl_divergence',
    'kld': 'kl_divergence',
    'kullback_leibler_divergence': 'kl_divergence',
    'cosine_similarity': 'cosine_similarity',
    'categorical_focal_crossentropy': 'categorical_focal_crossentropy',
    'categorical_crossentropy': 'categorical_crossentropy',
    'sparse_categorical_crossentropy': 'sparse_categorical_crossentropy',
    'binary_crossentropy': 'binary_crossentropy',
    'binary_focal_crossentropy': 'binary_focal_crossentropy',
    'binary_crossentropy_from_logits': 'binary_crossentropy_from_logits',
    'binary_focal_crossentropy_from_logits': 'binary_focal_crossentropy_from_logits',
}
IMPLEMENTED_LOSSES = {
    'mse',
    'mae',
    'mape',
    'msle',
    'kl_divergence',
    'cosine_similarity',
    'categorical_crossentropy',
    'sparse_categorical_crossentropy',
    'categorical_focal_crossentropy',
    'binary_crossentropy',
    'binary_focal_crossentropy',
    'binary_crossentropy_from_logits',
    'binary_focal_crossentropy_from_logits',
}
LOSS_ROWS = {}

# Keras optimizer options that change the update rule and that the firmware does not have
_KERAS_UNSUPPORTED = {
    'weight_decay': (None, 0, 0.0),
    'clipnorm': (None,),
    'clipvalue': (None,),
    'global_clipnorm': (None,),
    'use_ema': (False,),
    'loss_scale_factor': (None,),
    'gradient_accumulation_steps': (None,),
    'amsgrad': (False,),
    'centered': (False,),
}


class ConfigError(ValueError):
    """The training configuration is wrong."""


@dataclass
class OptimizerConfig:
    name: str
    params: dict = field(default_factory=dict)


@dataclass
class TrainingConfig:
    trainable: bool
    optimizer: OptimizerConfig | None = None
    losses: list = field(default_factory=list)
    batch_size: int = 1
    epochs: int = 1
    seed: int = 0
    strict_backward: bool = True
    static_storage: str | bool = 'auto'
    forward_style: str = 'registered'
    softmax_tables: str = 'unbiased'
    hidden_bits: int = HIDDEN_DEFAULTS['HiddenBits']
    hidden_integer_bits: int = HIDDEN_DEFAULTS['HiddenIntegerBits']
    scale_exponents: tuple = SCALE_EXPONENTS_DEFAULT

    @property
    def batch_size_log2(self):
        return self.batch_size.bit_length() - 1


def rule_key(name, params):
    """The update rule that a Keras optimizer and its options select: 'sgd', 'sgdm' (momentum), 'adam', ..."""
    if name == 'SGD':
        return 'sgdm' if params.get('momentum') else 'sgd'
    return name.lower()


def canonical_optimizer_name(name):
    for known in OPTIMIZERS:
        if str(name).lower() == known.lower():
            return known
    raise ConfigError(f'unknown optimizer {name!r}; accepted: {sorted(OPTIMIZERS)}')


def normalize_optimizer(optimizer):
    """Return the full, validated optimizer dict (Keras key names, defaults filled in) for a name or a partial dict."""
    options = {'name': optimizer} if isinstance(optimizer, str) else dict(optimizer)
    if 'name' not in options:
        raise ConfigError("Optimizer needs a 'name'")
    name = canonical_optimizer_name(options.pop('name'))
    allowed = OPTIMIZERS[name]
    for key in options:
        if key not in allowed:
            hint = f" (did you mean '{_KEY_HINTS[key]}'?)" if key in _KEY_HINTS and _KEY_HINTS[key] in allowed else ''
            raise ConfigError(f'unknown key {key!r} for optimizer {name}{hint}; accepted: {sorted(allowed)}')
    return {'name': name, **{key: options.get(key, default) for key, default in allowed.items()}}


def normalize_loss(loss):
    key = str(loss).lower()
    if key not in LOSS_ALIASES:
        raise ConfigError(f'unknown loss {loss!r}; accepted: {sorted(set(LOSS_ALIASES.values()))}')
    return LOSS_ALIASES[key]


def _bit_count(section, key, default, where=''):
    value = section.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ConfigError(f'{where}{key} must be a non-negative integer, got {value!r}')
    return value


def parse_training_config(hls_config):
    """Read and validate the training keys of an hls4ml config (the dict with Model and LayerName); raises ConfigError."""
    model = hls_config.get('Model', {})
    if not model.get('Trainable', False):
        return TrainingConfig(trainable=False)
    # hls4ml itself leaves the Model section open (it adds keys while converting, such as BitExact), so a key is refused
    # when it is not an upstream key and looks like one of ours spelled wrongly
    for key in model:
        if key in STOCK_MODEL_KEYS or key in TRAINABLE_MODEL_KEYS:
            continue
        close = difflib.get_close_matches(key, TRAINABLE_MODEL_KEYS, n=1, cutoff=0.75)
        if close:
            raise ConfigError(
                f'unknown key {key!r} in Model (did you mean {close[0]!r}?); trainable keys: {sorted(TRAINABLE_MODEL_KEYS)}'
            )
    if 'Optimizer' not in model:
        raise ConfigError("a trainable Model needs an 'Optimizer'")
    optimizer = normalize_optimizer(model['Optimizer'])
    losses = model.get('Losses')
    if not isinstance(losses, (list, tuple)) or not losses:
        raise ConfigError("Model needs 'Losses': a non-empty list of Keras loss names")
    batch_size = model.get('BatchSize')
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ConfigError(f'BatchSize must be a positive integer, got {batch_size!r}')
    if batch_size & (batch_size - 1):
        raise ConfigError(f'BatchSize must be a power of two (the batch average is a shift), got {batch_size}')
    epochs = model.get('Epochs', 1)
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ConfigError(f'Epochs must be a positive integer, got {epochs!r}')
    seed = model.get('Seed', 0)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError(f'Seed must be a non-negative integer, got {seed!r}')
    strict = model.get('StrictBackward', True)
    if not isinstance(strict, bool):
        raise ConfigError(f'StrictBackward must be True or False, got {strict!r}')
    static = model.get('StaticStorage', 'auto')
    if not (isinstance(static, bool) or static == 'auto'):
        raise ConfigError(f"StaticStorage must be 'auto', True or False, got {static!r}")
    style = model.get('ForwardStyle', 'registered')
    if style not in FORWARD_STYLES:
        raise ConfigError(f'ForwardStyle must be one of {FORWARD_STYLES}, got {style!r}')
    tables = model.get('SoftmaxTables', 'unbiased')
    layers = hls_config.get('LayerName', {})
    for where, value in [('Model', tables)] + [
        (f'LayerName.{n}', layer.get('SoftmaxTables', tables)) for n, layer in layers.items()
    ]:
        if value not in SOFTMAX_TABLES:
            raise ConfigError(f'{where}.SoftmaxTables must be one of {SOFTMAX_TABLES}, got {value!r}')
    hidden = {key: _bit_count(model, key, default) for key, default in HIDDEN_DEFAULTS.items()}
    for layer_name, layer_config in hls_config.get('LayerName', {}).items():
        for key in HIDDEN_DEFAULTS:
            _bit_count(layer_config, key, 0, where=f'LayerName.{layer_name}.')
    exponents = model.get('ScaleExponents', list(SCALE_EXPONENTS_DEFAULT))
    if (
        not isinstance(exponents, (list, tuple))
        or len(exponents) != 2
        or not all(isinstance(e, int) and not isinstance(e, bool) for e in exponents)
        or not -24 <= exponents[0] <= exponents[1] <= 24
    ):
        raise ConfigError(
            f'ScaleExponents must be [lowest, highest] integers, -24 <= lowest <= highest <= 24, got {exponents!r}'
        )
    name = optimizer.pop('name')
    return TrainingConfig(
        trainable=True,
        optimizer=OptimizerConfig(name, optimizer),
        losses=[normalize_loss(loss) for loss in losses],
        batch_size=batch_size,
        epochs=epochs,
        seed=seed,
        strict_backward=strict,
        static_storage=static,
        forward_style=style,
        softmax_tables=tables,
        hidden_bits=hidden['HiddenBits'],
        hidden_integer_bits=hidden['HiddenIntegerBits'],
        scale_exponents=tuple(exponents),
    )


def require_implemented(config):
    """Raise NotImplementedError, naming the feature row, for a rule or loss the firmware does not have yet."""
    if not config.trainable:
        return
    name, params = config.optimizer.name, config.optimizer.params
    key = rule_key(name, params)
    if key not in IMPLEMENTED_RULES:
        raise NotImplementedError(
            f'optimizer {name} with these options is not implemented yet (feature row {RULE_ROWS[key]})'
        )
    for loss in config.losses:
        if loss not in IMPLEMENTED_LOSSES:
            raise NotImplementedError(f'loss {loss} is not implemented yet (feature row {LOSS_ROWS[loss]})')


def layer_softmax_tables(hls_config, layer_name, config):
    """The softmax tables of a layer: its own ``SoftmaxTables`` key, else the model's."""
    return hls_config.get('LayerName', {}).get(layer_name, {}).get('SoftmaxTables', config.softmax_tables)


def layer_trainable(hls_config, layer_name, config):
    """Whether a layer is trained: its own ``Trainable`` key, else the model's."""
    own = hls_config.get('LayerName', {}).get(layer_name, {}).get('Trainable')
    return config.trainable if own is None else bool(own)


def _optimizer_from_keras(optimizer):
    """The Optimizer dict of a compiled Keras optimizer; refuses what the firmware cannot do."""
    keras_config = optimizer.get_config()
    name = canonical_optimizer_name(type(optimizer).__name__)
    for key, accepted in _KERAS_UNSUPPORTED.items():
        if key in keras_config and keras_config[key] not in accepted:
            raise ConfigError(
                f'the Keras optimizer has {key}={keras_config[key]!r}, which the training firmware does not support'
            )
    learning_rate = keras_config['learning_rate']
    if not isinstance(learning_rate, (int, float)):
        raise ConfigError('a learning-rate schedule is not supported: give a number (the rate is also a run-time argument)')
    return normalize_optimizer({'name': name, **{key: keras_config[key] for key in OPTIMIZERS[name] if key in keras_config}})


# the parameters of the Keras loss objects that the firmware loss has fixed: name -> {parameter: the value it is built with}
_KERAS_LOSS_DEFAULTS = {
    'categorical_crossentropy': {'label_smoothing': 0.0},
    'categorical_focal_crossentropy': {'alpha': 0.25, 'gamma': 2.0, 'label_smoothing': 0.0, 'from_logits': False},
    'binary_crossentropy': {'label_smoothing': 0.0},
    'binary_focal_crossentropy': {'gamma': 2.0, 'apply_class_balancing': False, 'label_smoothing': 0.0},
}
# the binary cross-entropies that have a from-logits kernel (the output of the model is the logits and the loss takes the
# sigmoid)
_KERAS_FROM_LOGITS = ('binary_crossentropy', 'binary_focal_crossentropy')


def _loss_from_keras(loss):
    if isinstance(loss, str):
        return normalize_loss(loss)
    name = normalize_loss(getattr(loss, 'name', loss))
    for parameter, default in _KERAS_LOSS_DEFAULTS.get(name, {}).items():
        value = getattr(loss, parameter, default)
        if value != default:
            raise ConfigError(
                f'the Keras loss {getattr(loss, "name", loss)} has {parameter}={value!r}: the firmware has the loss at its '
                f'Keras default ({parameter}={default!r}) only'
            )
    if name in _KERAS_FROM_LOGITS and getattr(loss, 'from_logits', False):
        name += '_from_logits'
    return name


# Keras layers that drop units at random in training; hls4ml's converter removes them (they do nothing at inference)
DROPOUT_CLASSES = (
    'Dropout',
    'AlphaDropout',
    'GaussianDropout',
    'SpatialDropout1D',
    'SpatialDropout2D',
    'SpatialDropout3D',
)


def _all_layers(model):
    for layer in model.layers:
        yield layer
        if hasattr(layer, 'layers'):  # a nested model
            yield from _all_layers(layer)


def check_dropout(model):
    """A dropout layer of rate 0 is the identity; one above 0 is an error.

    Upstream's converter would drop it silently and the firmware would train a different model from Keras'; the rate can
    only be read here, before the conversion."""
    for layer in _all_layers(model):
        rate = getattr(layer, 'rate', None)
        if type(layer).__name__ in DROPOUT_CLASSES and rate:
            raise ConfigError(
                f'layer {layer.name!r} is a {type(layer).__name__} of rate {rate}: the training firmware has no dropout '
                "(hls4ml's converter removes the layer), so it would not train the model Keras trains. Remove the layer "
                'or set its rate to 0 to train without it'
            )


def check_layer_normalization(model):
    """A LayerNormalization without gamma or beta, or with RMS scaling, is refused.

    hls4ml turns a missing gamma or beta into constants (ones, zeros) that the firmware would train and Keras' layer does not
    have, and its converter ignores ``rms_scaling``: either way the firmware would train another model than Keras'."""
    for layer in _all_layers(model):
        if type(layer).__name__ != 'LayerNormalization':
            continue
        for key, wanted in (('scale', True), ('center', True), ('rms_scaling', False)):
            value = getattr(layer, key, wanted)
            if bool(value) != wanted:
                raise ConfigError(
                    f'layer {layer.name!r} is a LayerNormalization with {key}={value}: the training firmware trains the '
                    'gamma and the beta of the layer as Keras defines it (scale=True, center=True, no RMS scaling)'
                )


def check_attention(model):
    """A MultiHeadAttention without biases is refused.

    hls4ml's layer has the four biases as weights (zeros when the Keras layer has none) and the firmware would train them;
    Keras' layer has none, so the model trained would not be the Keras model."""
    for layer in _all_layers(model):
        if type(layer).__name__ == 'MultiHeadAttention' and layer._query_dense.bias is None:
            raise ConfigError(
                f'layer {layer.name!r} is a MultiHeadAttention with use_bias=False: the training firmware trains '
                'the biases of the layer as Keras defines it (use_bias=True)'
            )


def config_from_keras_model(
    model,
    trainable=True,
    optimizer=None,
    loss=None,
    batch_size=None,
    epochs=1,
    seed=0,
    granularity='name',
    default_precision=DEFAULT_PRECISION,
    **kwargs,
):
    """hls4ml's ``config_from_keras_model`` plus the training keys.

    With ``trainable=False`` the result is exactly upstream's. The optimizer and the loss are taken from the arguments, else
    from the compiled model; ``batch_size`` has no default.
    """
    from hls4ml.utils import config_from_keras_model as stock_config

    if not trainable:
        return stock_config(model, granularity=granularity, **kwargs)
    check_dropout(model)
    check_layer_normalization(model)
    check_attention(model)
    config = stock_config(model, granularity=granularity, default_precision=default_precision, **kwargs)
    if optimizer is None:
        optimizer = _optimizer_from_keras(model.optimizer) if getattr(model, 'optimizer', None) is not None else 'Adam'
    if loss is None:
        compiled_loss = getattr(model, 'loss', None)
        if compiled_loss is None:
            raise ConfigError('give loss= or compile the model with a loss')
        loss = _loss_from_keras(compiled_loss)
    if batch_size is None:
        raise ConfigError('give batch_size= (a power of two)')
    losses = list(loss) if isinstance(loss, (list, tuple)) else [loss]
    precision = config['Model'].get('Precision', default_precision)
    if not isinstance(precision, dict):
        precision = {'default': precision}
    defaults = {var: precision['default'] for var in TRAINING_PRECISION_VARS}
    if precision['default'] == DEFAULT_PRECISION:
        defaults['opt_v'] = SECOND_MOMENT_PRECISION
    config['Model']['Precision'] = {**defaults, **precision}
    config['Model'].update(
        {
            'Trainable': True,
            'Optimizer': normalize_optimizer(optimizer),
            'Losses': [normalize_loss(item) for item in losses],
            'BatchSize': batch_size,
            'Epochs': epochs,
            'Seed': seed,
        }
    )
    parse_training_config(config)  # fail now, not at write time
    return config
