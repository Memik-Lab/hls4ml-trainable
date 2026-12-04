"""UTIL-FXP: fixed-point helpers of the training kernels, compared with float references."""

import math

import pytest
from trainable_utils import run_cpp


def _rshift_ref(x, shift, frac_bits):
    """Round half away from zero at the LSB left after the shift, as the kernel documents."""
    scaled = abs(x) * 2**frac_bits / 2**shift
    return math.copysign(math.floor(scaled + 0.5), x) / 2**frac_bits


def test_rshift_round_sat_matches_round_half_away(tmp_path):
    values = [1.5, -1.5, 3.0, -3.0, 0.0625, -0.0625, 0.0009765625, -0.0009765625, 7.25, -7.25]
    shifts = [1, 2, 3, 4]
    body = ''.join(
        f'printf("%.12f\\n", (double)autograd::rshift_round_sat(ap_fixed<16, 6>({v}), {s}));\n'
        for v in values
        for s in shifts
    )
    out = run_cpp(tmp_path, '#include <cstdio>\n#include "autograd/fxp_utils.h"\nint main() {\n' + body + '}\n')
    got = [float(x) for x in out.split()]
    want = [_rshift_ref(v, s, 10) for v in values for s in shifts]
    assert got == pytest.approx(want, abs=1e-12)


def test_rshift_round_sat_zero_and_huge_shifts(tmp_path):
    src = """
#include <cstdio>
#include "autograd/fxp_utils.h"
int main() {
    printf("%.6f\\n", (double)autograd::rshift_round_sat(ap_fixed<16, 6>(2.5), 0));
    printf("%.6f\\n", (double)autograd::rshift_round_sat(ap_fixed<16, 6>(2.5), 17));
    printf("%.6f\\n", (double)autograd::rshift_round_sat(ap_fixed<16, 6>(-2.5), 40));
    printf("%d\\n", (int)autograd::rshift_round_sat(ap_int<8>(-100), 1));
    printf("%d\\n", (int)autograd::rshift_round_sat(ap_int<8>(100), 2));
}
"""
    out = run_cpp(tmp_path, src).split()
    assert [float(x) for x in out[:3]] == [2.5, 0.0, 0.0]
    assert [int(x) for x in out[3:]] == [-50, 25]


def test_abs_and_clip(tmp_path):
    src = """
#include <cstdio>
#include "autograd/fxp_utils.h"
int main() {
    typedef ap_fixed<16, 6> fx;
    printf("%.4f %.4f %.4f\\n", (double)autograd::fxp_abs(fx(-2.25)), (double)autograd::fxp_abs(ap_ufixed<16, 6>(2.25)),
           autograd::fxp_abs(-1.5));
    printf("%.4f %.4f %.4f\\n", (double)autograd::fxp_clip01(fx(-0.5)), (double)autograd::fxp_clip01(fx(0.25)),
           (double)autograd::fxp_clip01(fx(3)));
}
"""
    lines = run_cpp(tmp_path, src).splitlines()
    assert [float(x) for x in lines[0].split()] == [2.25, 2.25, 1.5]
    assert [float(x) for x in lines[1].split()] == [0.0, 0.25, 1.0]


@pytest.mark.parametrize(
    'value, expected', [(0.3, -1), (0.5, -1), (0.51, 0), (1.0, 0), (1.01, 1), (5.0, 3), (-5.0, 3), (0.0, -32768)]
)
def test_ceil_log2_of_fixed(tmp_path, value, expected):
    call = f'(int)autograd::ceil_log2_fixed(ap_fixed<16, 6>({value}))'
    src = '#include <cstdio>\n#include "autograd/fxp_utils.h"\n' + f'int main() {{ printf("%d\\n", {call}); }}\n'
    assert int(run_cpp(tmp_path, src)) == expected


def test_msb_index(tmp_path):
    src = """
#include <cstdio>
#include "autograd/fxp_utils.h"
int main() {
    printf("%d %d %d %d\\n", autograd::msb_index<16>(ap_uint<16>(0)), autograd::msb_index<16>(ap_uint<16>(1)),
           autograd::msb_index<16>(ap_uint<16>(8)), autograd::msb_index<16>(ap_uint<16>(0x8001)));
}
"""
    assert [int(x) for x in run_cpp(tmp_path, src).split()] == [-1, 0, 3, 15]


def test_sqrt_exp_log_against_math(tmp_path):
    xs = [0.25, 0.5, 1.0, 2.0, 3.5]
    body = ''.join(
        f'printf("%.9f %.9f %.9f\\n", (double)autograd::fxp_sqrt(ap_fixed<32, 8>({x})), '
        f'(double)autograd::fxp_exp(ap_fixed<32, 8>(-{x})), (double)autograd::fxp_log_pos(ap_fixed<32, 8>({x})));\n'
        for x in xs
    )
    out = run_cpp(tmp_path, '#include <cstdio>\n#include "autograd/fxp_utils.h"\nint main() {\n' + body + '}\n').splitlines()
    for x, line in zip(xs, out):
        sqrt_got, exp_got, log_got = (float(v) for v in line.split())
        assert sqrt_got == pytest.approx(math.sqrt(x), abs=1e-6)
        assert exp_got == pytest.approx(math.exp(-x), abs=0.02), 'exp is a 5-squaring approximation: 2e-2 on [-3.5, 0]'
        assert log_got == pytest.approx(math.log(x), abs=0.03), 'log is a 3-term series after range reduction: 3e-2'
