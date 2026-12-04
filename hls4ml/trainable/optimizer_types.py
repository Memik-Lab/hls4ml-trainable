"""The update rule of a training configuration and the type of its hyper-parameters.

The hyper-parameters (learning rate, betas, epsilon, ...) are held in one fixed-point type, ``opt_scalar_t``, with
three integer bits, so that it can hold 1 (an earlier type with one integer bit could not, and ``1 - beta`` came out
wrong) and up to 3.99, and with as many fractional bits as the smallest number that matters needs for a relative
error of 2^-16: the smallest of every hyper-parameter and, for the decay rates, of ``1 - rate``.
"""

import math
from dataclasses import dataclass

from hls4ml.trainable.config import ConfigError, TrainingConfig, require_implemented, rule_key

GUARD_BITS = 16
INTEGER_BITS = 3
LIMIT = 2.0 ** (INTEGER_BITS - 1)  # the largest magnitude the type holds is just below this (signed)

_RATES = ('beta_1', 'beta_2', 'rho', 'momentum')  # in [0, 1): both the rate and 1 - rate must be held


@dataclass(frozen=True)
class ScalarType:
    width: int
    integer: int
    fractional: int

    @property
    def cpp(self):
        return f'ap_fixed<{self.width}, {self.integer}, AP_RND, AP_SAT>'


RULE_TYPES = {
    'sgd': 'Sgd',
    'sgdm': 'Sgdm',
    'adam': 'Adam',
    'rmsprop': 'RmsProp',
    'adadelta': 'AdaDelta',
    'adagrad': 'AdaGrad',
}


def rule_of(optimizer):
    """The key of the update rule ('sgd', 'sgdm', 'adam', ...); NotImplementedError names the row of a missing one."""
    require_implemented(TrainingConfig(trainable=True, optimizer=optimizer, losses=['mse']))
    return rule_key(optimizer.name, optimizer.params)


def rule_cpp(optimizer):
    """The C++ type of the rule: ``autograd::Sgd``, ``autograd::Sgdm<true>`` (Nesterov), ``autograd::Adam``, ..."""
    key = rule_of(optimizer)
    name = f'autograd::{RULE_TYPES[key]}'
    return f'{name}<{str(bool(optimizer.params["nesterov"])).lower()}>' if key == 'sgdm' else name


def rule_header(optimizer):
    """The header of the rule, relative to firmware/."""
    return f'autograd/{rule_of(optimizer)}.h'


def _bits(number):
    return max(0, math.ceil(-math.log2(number)))


def derive_scalar_type(optimizer):
    """The ScalarType that holds every hyper-parameter of an OptimizerConfig; ConfigError for values it cannot hold."""
    numbers = []
    for key, value in optimizer.params.items():
        if isinstance(value, bool):
            continue
        if key in _RATES:
            if not 0 <= value < 1:
                raise ConfigError(f'{key} must be in [0, 1), got {value}')
            if value > 0:
                numbers += [value, 1 - value]
        elif key in ('learning_rate', 'epsilon'):
            if not 0 < value < LIMIT:
                raise ConfigError(f'{key} must be in (0, {LIMIT:g}), got {value}')
            numbers.append(value)
        elif value:
            if not 0 < value < LIMIT:
                raise ConfigError(f'{key} must be in (0, {LIMIT:g}), got {value}')
            numbers.append(value)
    fractional = max(_bits(number) for number in numbers) + GUARD_BITS
    return ScalarType(INTEGER_BITS + fractional, INTEGER_BITS, fractional)
