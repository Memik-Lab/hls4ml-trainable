"""UTIL-SIGMOID: e^-a, the sigmoid and the tail of the softplus, exact to the type they are held in (autograd/fxp_exp.h).

The binary cross-entropy of logits (LOSS-BCE) needs sigmoid(z) for its gradient and ln(1 + e^-|z|) for its value, as exact
as Keras' float64 ones are. ``fxp_exp_neg`` splits a = n ln 2 + r, sums the Taylor series of e^-r (r < ln 2, 13 terms, error
below 1e-12) and shifts by n; ``fxp_sigmoid`` is 1/(1 + e^-z) for z >= 0 and e^z/(1 + e^z) below, so that it never divides by
a large number; ``fxp_softplus_tail`` is ``fxp_ln(1 + e^-a)`` (``fxp_ln`` of fxp_log.h).
"""

import numpy as np
import pytest
from trainable_utils import run_cpp


def _program(function, x, type_name):
    values = ', '.join(repr(float(v)) for v in x)
    return f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/fxp_exp.h"
typedef {type_name} T;
int main() {{
    double x_in[{len(x)}] = {{{values}}};
    for (int i = 0; i < {len(x)}; i++) {{
        T x = x_in[i];
        printf("%.17g %.17g\\n", (double)x, (double)autograd::{function}(x));
    }}
}}
"""


def _run(tmp_path, function, x, type_name):
    rows = np.array([line.split() for line in run_cpp(tmp_path, _program(function, x, type_name)).splitlines()], dtype=float)
    return rows[:, 0], rows[:, 1]


GRID = np.concatenate([np.linspace(0, 20, 161), [0.5 * np.log(2), np.log(2), 2 * np.log(2), 40.0, 100.0]])


def test_exp_neg_is_exact_to_a_billionth_in_a_wide_type(tmp_path):
    a, got = _run(tmp_path, 'fxp_exp_neg', GRID, 'ap_fixed<64,24,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, np.exp(-a), atol=2e-9, rtol=1e-7)


def test_exp_neg_is_exact_to_its_quantum_in_a_narrow_type(tmp_path):
    a, got = _run(tmp_path, 'fxp_exp_neg', GRID[GRID < 12], 'ap_fixed<24,10,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, np.exp(-a), atol=1.5 * 2**-14)


def test_sigmoid_is_exact_on_both_sides_of_zero(tmp_path):
    z = np.concatenate([GRID, -GRID])
    z, got = _run(tmp_path, 'fxp_sigmoid', z, 'ap_fixed<64,24,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, 1 / (1 + np.exp(-z)), atol=2e-9)


def test_sigmoid_of_zero_is_a_half_and_it_saturates_without_wrapping(tmp_path):
    z, got = _run(tmp_path, 'fxp_sigmoid', np.array([0.0, 60.0, -60.0]), 'ap_fixed<32,10,AP_RND,AP_SAT>')
    assert got[0] == 0.5 and got[1] == 1.0 and got[2] == 0.0


def test_softplus_tail_is_ln_of_one_plus_e_to_minus_a(tmp_path):
    a, got = _run(tmp_path, 'fxp_softplus_tail', GRID, 'ap_fixed<64,24,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, np.log1p(np.exp(-a)), atol=2e-9)


@pytest.mark.parametrize('function', ['fxp_exp_neg', 'fxp_softplus_tail'])
def test_the_value_at_zero(tmp_path, function):
    _, got = _run(tmp_path, function, np.array([0.0]), 'ap_fixed<48,16,AP_RND,AP_SAT>')
    assert got[0] == pytest.approx(1.0 if function == 'fxp_exp_neg' else np.log(2), abs=1e-9)
