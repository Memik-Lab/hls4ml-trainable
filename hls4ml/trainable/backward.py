"""The backward walk: which layers the gradient has to pass through, and with what.

A layer needs a backward step when it is trained (has parameters and is not frozen) or has a trained layer upstream
(its input gradient feeds that layer). Such a layer without a backward kernel is an error, never a silent pass-through.
Two explicit ways out, both visible in the config:

* ``LayerName.<layer>.Backward: 'identity'`` on a *frozen* layer: the gradient passes through it unchanged (flagged
  ``override-identity``); ``'stop'``: the walk ends at that layer, so nothing upstream of it may be trained.
* ``Model.StrictBackward: False``: layers without a kernel are let through with a warning (flagged ``unchecked-identity``).
"""

import warnings
from dataclasses import dataclass

from hls4ml.trainable import kinds
from hls4ml.trainable.config import ConfigError, layer_trainable, parse_training_config

BACKWARD_VALUES = ('identity', 'stop')


class BackwardSupportError(NotImplementedError):
    """A layer on the gradient path cannot be trained."""


@dataclass
class BackwardStep:
    layer: object
    kind: object  # BackwardKind, None for the overrides
    mode: str  # 'kernel', 'override-identity' or 'unchecked-identity'


class BackwardPlan(list):
    """Steps from the output to the input; ``needed`` holds the names of all layers the gradient passes through."""

    def __init__(self, steps, needed):
        super().__init__(steps)
        self.needed = needed


def _override(hls_config, layer):
    value = hls_config.get('LayerName', {}).get(layer.name, {}).get('Backward')
    if value is not None and value not in BACKWARD_VALUES:
        raise ConfigError(f'LayerName.{layer.name}.Backward must be one of {BACKWARD_VALUES}, got {value!r}')
    return value


def plan_backward(model):
    """Return the BackwardPlan of a trainable model; raise BackwardSupportError for layers that cannot be trained."""
    hls_config = model.config.config['HLSConfig']
    training = parse_training_config(hls_config)
    layers = list(model.get_layers())
    producers = {out: layer for layer in layers for out in layer.outputs}

    def upstream(layer):
        return [producers[name] for name in layer.inputs if name in producers]

    override = {layer.name: _override(hls_config, layer) for layer in layers}
    trainable = {
        layer.name: bool(layer_trainable(hls_config, layer.name, training)) and any(True for _ in layer.get_weights())
        for layer in layers
    }

    reached = {layer.name: False for layer in layers}
    for name in model.outputs:
        reached[producers[name].name] = True
    for layer in reversed(layers):
        if reached[layer.name] and override[layer.name] != 'stop':
            for source in upstream(layer):
                reached[source.name] = True

    cut_off = [name for name, is_trained in trainable.items() if is_trained and not reached[name] and name in override]
    cut_off = [name for name in cut_off if model.graph[name].class_name != 'Input']
    if cut_off:
        raise BackwardSupportError(
            f'trainable layers {cut_off} receive no gradient (a Backward: stop above them, or no path to the output): '
            'freeze them with Trainable: False'
        )

    needed = {}
    for layer in layers:
        passes_gradient = override[layer.name] != 'stop' and any(needed[source.name] for source in upstream(layer))
        needed[layer.name] = reached[layer.name] and (trainable[layer.name] or passes_gradient)

    steps, missing = [], []
    for layer in reversed(layers):
        if not needed[layer.name]:
            continue
        kind = kinds.kind_of(layer)
        if override[layer.name] == 'identity':
            if trainable[layer.name]:
                raise BackwardSupportError(
                    f"layer {layer.name!r} is trainable: Backward: 'identity' is for frozen layers (set Trainable: False)"
                )
            steps.append(BackwardStep(layer, None, 'override-identity'))
        elif kind is None:
            if trainable[layer.name] or training.strict_backward:
                missing.append(f'{layer.name} ({kinds.missing_kernel_hint(layer.class_name)})')
            else:
                warnings.warn(f'{layer.name}: {kinds.missing_kernel_hint(layer.class_name)}; the gradient passes unchanged')
                steps.append(BackwardStep(layer, None, 'unchecked-identity'))
        elif not (kind.terminal or kind.identity):
            try:
                kind.check(layer)
            except kinds.UnsupportedLayer as error:
                raise BackwardSupportError(f'layer {layer.name!r}: {error}') from error
            steps.append(BackwardStep(layer, kind, 'kernel'))
    if missing:
        raise BackwardSupportError(
            'cannot train, layers on the gradient path without a backward kernel: '
            + '; '.join(missing)
            + ". Freeze a layer and set LayerName.<layer>.Backward to 'identity' to let the gradient through it, "
            + 'or set Model.StrictBackward to False (results are then flagged)'
        )
    return BackwardPlan(steps, {name for name, flag in needed.items() if flag})
