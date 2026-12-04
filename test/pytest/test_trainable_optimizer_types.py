"""INF-OPT-TYPES: the update rule of a configuration and the fixed-point type that holds its hyper-parameters."""

import pytest

from hls4ml.trainable import config as tcfg
from hls4ml.trainable import optimizer_types as otypes


def _full(name, params):
    full = tcfg.normalize_optimizer({'name': name, **params})
    full.pop('name')
    return full


def _opt(name, **params):
    return tcfg.OptimizerConfig(name, _full(name, params))


def _relative_error(value, fractional):
    quantum = 2.0**-fractional
    return abs(round(value / quantum) * quantum - value) / abs(value)


def test_the_rule_names():
    assert otypes.rule_of(_opt('SGD')) == 'sgd'
    assert otypes.rule_of(_opt('Adam')) == 'adam'


def test_rules_without_firmware_say_which_row_adds_them(monkeypatch):
    monkeypatch.setattr(tcfg, 'IMPLEMENTED_RULES', {'sgd', 'adam'})
    with pytest.raises(NotImplementedError, match='OPT-ADAGRAD'):
        otypes.rule_of(_opt('Adagrad'))


@pytest.mark.parametrize(
    'optimizer',
    [
        _opt('SGD', learning_rate=0.125),
        _opt('SGD', learning_rate=3e-5),
        _opt('Adam'),
        _opt('Adam', learning_rate=2e-3, beta_1=0.95, beta_2=0.999999, epsilon=1e-9),
        _opt('Adam', beta_2=0.5, epsilon=0.25),
    ],
)
def test_every_hyper_parameter_is_held_to_the_guard_precision(optimizer):
    scalar = otypes.derive_scalar_type(optimizer)
    assert scalar.integer == 3, 'the type can hold 1 (the earlier type, ap_fixed<W,1>, could not: 1 - beta came out wrong)'
    assert scalar.width == scalar.integer + scalar.fractional
    for key, value in optimizer.params.items():
        if isinstance(value, bool) or not value:
            continue
        for number in {value, 1 - value} if key.startswith('beta') else {value}:
            if number > 0:
                assert _relative_error(number, scalar.fractional) <= 2.0**-otypes.GUARD_BITS, (key, number)
    assert scalar.cpp == f'ap_fixed<{scalar.width}, 3, AP_RND, AP_SAT>'


def test_one_minus_beta_is_exact_enough_for_betas_near_one():
    scalar = otypes.derive_scalar_type(_opt('Adam', beta_2=0.9999))
    assert _relative_error(1 - 0.9999, scalar.fractional) <= 2.0**-otypes.GUARD_BITS


@pytest.mark.parametrize(
    'params, message',
    [
        ({'learning_rate': 0.0}, 'learning_rate'),
        ({'learning_rate': -0.1}, 'learning_rate'),
        ({'learning_rate': 4.5}, 'learning_rate'),
        ({'beta_1': 1.0}, 'beta_1'),
        ({'beta_2': -0.1}, 'beta_2'),
        ({'epsilon': 0.0}, 'epsilon'),
    ],
)
def test_values_the_type_cannot_hold_are_errors(params, message):
    with pytest.raises(tcfg.ConfigError, match=message):
        otypes.derive_scalar_type(_opt('Adam', **params))
