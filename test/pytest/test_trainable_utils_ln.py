"""UTIL-LN: the accurate natural logarithm of the losses that differentiate it (autograd/fxp_log.h), against math.log.

``autograd::fxp_log_pos`` (fxp_utils.h) is a 3-term series and is only good for the value of a loss that is reported (0.03).
The gradient of a loss that contains a logarithm (MSLE) needs a logarithm as accurate as the types it is held in, so
``autograd::fxp_ln`` reduces its argument to [1/sqrt(2), sqrt(2)) and sums five terms of the series of 2 atanh((m-1)/(m+1)),
whose truncation error is below 1e-9: the result is as exact as its type (one quantum, from the final rounding).
"""

import math

import numpy as np
import pytest
from trainable_utils import run_cpp


def _values():
    rng = np.random.default_rng(0)
    grid = 2.0 ** rng.uniform(-18, 9, 200)  # across 27 octaves
    edges = [
        1.0,
        2.0,
        0.5,
        2.0**-17,
        2.0**9,
        math.sqrt(2) - 1e-3,
        math.sqrt(2) + 1e-3,
        1 / math.sqrt(2) - 1e-3,
        1.0 + 2**-20,
    ]
    return np.concatenate([grid, edges])


def _program(x, type_name):
    values = ', '.join(repr(float(v)) for v in x)
    return f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/fxp_log.h"
typedef {type_name} T;
int main() {{
    double x_in[{len(x)}] = {{{values}}};
    for (int i = 0; i < {len(x)}; i++) {{
        T x = x_in[i];
        printf("%.17g %.17g\\n", (double)x, (double)autograd::fxp_ln(x));
    }}
}}
"""


def _run(tmp_path, x, type_name):
    rows = np.array([line.split() for line in run_cpp(tmp_path, _program(x, type_name)).splitlines()], dtype=float)
    return rows[:, 0], rows[:, 1]


def test_a_wide_type_is_exact_to_a_millionth(tmp_path):
    x, got = _run(tmp_path, _values(), 'ap_fixed<64,24,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, np.log(x), atol=1e-8)


def test_a_narrow_type_is_exact_to_its_quantum(tmp_path):
    x_in = _values()
    x_in = x_in[(x_in > 2**-10) & (x_in < 2**9)]
    x, got = _run(tmp_path, x_in, 'ap_fixed<24,10,AP_RND,AP_SAT>')  # 14 fractional bits
    np.testing.assert_allclose(got, np.log(x), atol=1.5 * 2**-14)


def test_it_beats_the_three_term_series_where_that_one_is_worst(tmp_path):
    # the 3-term series is 0.03 off at the powers of two: this one is not
    x, got = _run(tmp_path, 2.0 ** np.arange(-8, 8), 'ap_fixed<64,24,AP_RND,AP_SAT>')
    np.testing.assert_allclose(got, np.log(x), atol=1e-8)


@pytest.mark.parametrize('bad', [0.0, -1.0])
def test_a_value_that_is_not_positive_gives_zero_like_fxp_log_pos(tmp_path, bad):
    _, got = _run(tmp_path, np.array([bad]), 'ap_fixed<48,16>')
    assert got[0] == 0.0
