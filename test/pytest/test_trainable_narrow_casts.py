"""NARROW-CASTS: exact narrow casts and multiply-accumulate folding (nnet_utils/nnet_narrow.h), against exact integers.

``narrow_cast<G>(x)`` is the value ``(G)x`` held in a type with G's integer bits and only min(x's, G's) fractional bits,
so that every product and sum that follows is the same number as with ``(G)x``. The oracle here is Python's integers:
the value ``(G)x`` is computed from the raw bits of x with G's rounding and overflow rules, and the C++ result must have
exactly those bits (and the products formed from it equal the products of the wide cast).
"""

import math
import random

import pytest
from trainable_utils import run_cpp

# (F, G): x of type F is cast to G; both are described by (signed, width, integer bits) and, for G, rounding and overflow
CASES = [
    ('ap_fixed<20, 4>', 'ap_fixed<37, 9>', (True, 20, 4), (True, 37, 9, 'TRN', 'WRAP')),  # F has fewer fractional bits
    ('ap_fixed<30, 6>', 'ap_fixed<16, 8, AP_RND, AP_SAT>', (True, 30, 6), (True, 16, 8, 'RND', 'SAT')),  # F has more
    ('ap_fixed<24, 12>', 'ap_fixed<16, 8, AP_RND, AP_SAT>', (True, 24, 12), (True, 16, 8, 'RND', 'SAT')),  # saturates
    ('ap_fixed<24, 12>', 'ap_fixed<16, 8>', (True, 24, 12), (True, 16, 8, 'TRN', 'WRAP')),  # wraps
    ('ap_ufixed<12, 2>', 'ap_fixed<37, 9>', (False, 12, 2), (True, 37, 9, 'TRN', 'WRAP')),  # unsigned source
    ('ap_fixed<18, 2, AP_RND, AP_SAT>', 'ap_fixed<18, 2, AP_RND, AP_SAT>', (True, 18, 2), (True, 18, 2, 'RND', 'SAT')),
]


def _expected_raw(raw_x, f, g):
    """Raw integer (at the narrow type's fractional bits) of (G)x, computed with Python integers."""
    _, f_width, f_int = f
    _, g_width, g_int, rounding, overflow = g
    f_frac, g_frac = f_width - f_int, g_width - g_int
    scaled = raw_x * 2**g_frac / 2**f_frac  # in units of G's LSB (an exact binary fraction)
    value = math.floor(scaled + 0.5) if rounding == 'RND' else math.floor(scaled)
    low, high = -(2 ** (g_width - 1)), 2 ** (g_width - 1) - 1
    if overflow == 'SAT':
        value = max(low, min(high, value))
    else:
        value = (value - low) % 2**g_width + low
    narrow_frac = min(f_frac, g_frac)
    assert value % 2 ** (g_frac - narrow_frac) == 0  # the low bits of (G)x are zero: that is what makes the cast exact
    return value >> (g_frac - narrow_frac), narrow_frac


def _raw_values(f, count=160, seed=3):
    signed, width, _ = f
    rng = random.Random(seed)
    low, high = (-(2 ** (width - 1)), 2 ** (width - 1) - 1) if signed else (0, 2**width - 1)
    edges = [low, high, 0, 1, high // 2, low // 2, -1 if signed else 2]
    return edges + [rng.randint(low, high) for _ in range(count)]


def _program(f_type, g_type, raws, signed, width):
    mask = 2**width - 1
    literal = ', '.join(f'{r & mask}ULL' for r in raws)
    return f"""
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_narrow.h"
typedef {f_type} F;
typedef {g_type} G;
int main() {{
    const unsigned long long raws[] = {{{literal}}};
    G g_values[4];
    g_values[0] = G(1.25); g_values[1] = G(-3.5); g_values[2] = G(0.0078125); g_values[3] = G(-0.999);
    ap_fixed<80, 40> wide_sum = 0, narrow_sum = 0;
    printf("%d %d\\n", (int)nnet::narrow_of<G, F>::type::width, (int)nnet::narrow_of<G, F>::type::iwidth);
    for (unsigned k = 0; k < sizeof(raws) / sizeof(raws[0]); k++) {{
        F x;
        x.range() = raws[k];
        typename nnet::narrow_of<G, F>::type n = nnet::narrow_cast<G>(x);
        G wide = (G)x;
        int same = (n == wide);  // numerically equal (the comparison is exact for ap_fixed)
        for (int j = 0; j < 4; j++) {{
            ap_fixed<150, 70> a = n * g_values[j];
            ap_fixed<150, 70> b = wide * g_values[j];
            same = same && (a == b);
            narrow_sum += (ap_fixed<80, 40>)a;
            wide_sum += (ap_fixed<80, 40>)b;
        }}
        // the raw integer of n: exact through a double (the narrow types here are at most 37 bits wide)
        typedef nnet::narrow_of<G, F>::type N;
        long long bits = (long long)(n.to_double() * (double)(1ULL << (N::width - N::iwidth)));
        printf("%lld %d\\n", bits, same);
    }}
    printf("%d\\n", (int)(narrow_sum == wide_sum));
}}
"""


@pytest.mark.parametrize('f_type, g_type, f, g', CASES, ids=[f'{c[0]}->{c[1]}' for c in CASES])
def test_the_narrow_cast_is_the_wide_cast_bit_for_bit(tmp_path, f_type, g_type, f, g):
    raws = _raw_values(f)
    # signed values are given to the program as two's complement of the width of F
    out = run_cpp(tmp_path, _program(f_type, g_type, raws, f[0], f[1])).splitlines()
    width, iwidth = (int(v) for v in out[0].split())
    expected = [_expected_raw(r, f, g) for r in raws]
    assert iwidth == g[2]  # G's integer bits
    assert width == g[2] + expected[0][1]  # plus min(x's, G's) fractional bits
    lines = [line.split() for line in out[1 : 1 + len(raws)]]
    assert [int(raw) for raw, _ in lines] == [raw for raw, _ in expected]
    assert all(flag == '1' for _, flag in lines), 'a product of the narrow value differs from the product of (G)x'
    assert out[-1] == '1'  # and so does the sum of all the products


def test_the_narrow_type_has_fewer_bits_than_g_when_x_has_few_fractional_bits(tmp_path):
    src = """
#include <cstdio>
#include "ap_fixed.h"
#include "nnet_utils/nnet_narrow.h"
int main() {
    typedef ap_fixed<37, 9> G;
    printf("%d %d %d\\n", (int)nnet::frac_bits_of<ap_fixed<20, 4> >::value, (int)nnet::frac_bits_of<ap_ufixed<8, 8> >::value,
           (int)nnet::frac_bits_of<G>::value);
    printf("%d\\n", (int)nnet::narrow_of<G, ap_fixed<20, 4> >::type::width);   // 9 + 16
    printf("%d\\n", (int)nnet::narrow_of<G, ap_fixed<60, 10> >::type::width);  // 9 + 28: never wider than G
    printf("%d\\n", (int)nnet::narrow_of<G, ap_ufixed<8, 8> >::type::width);   // 9 + 0
    printf("%d\\n", (int)nnet::exact_narrow<G, 5>::type::width);               // 9 + 5
}
"""
    out = run_cpp(tmp_path, src).split()
    assert [int(v) for v in out] == [16, 0, 28, 25, 37, 9, 14]


def test_mac_fold_divides_the_work_by_the_largest_of_the_folds_that_fits(tmp_path):
    src = """
#include <cstdio>
#include "nnet_utils/nnet_narrow.h"
int main() {
    static_assert(nnet::mac_fold(8) == 4 && nnet::mac_fold(12) == 4, "multiples of the fold");
    static_assert(nnet::mac_fold(6) == 2 && nnet::mac_fold(10) == 2, "even, not a multiple");
    static_assert(nnet::mac_fold(7) == 1 && nnet::mac_fold(1) == 1, "odd");
    static_assert(nnet::mac_fold2(8, 6) == 2 && nnet::mac_fold2(8, 12) == 4, "fold of two loops");
    static_assert(nnet::mac_fold2(7, 8) == 1, "fold of two loops, one odd");
    printf("%d %d %d %d\\n", nnet::mac_fold(16), nnet::mac_fold(18), nnet::mac_fold(9), nnet::mac_fold2(16, 18));
}
"""
    assert [int(v) for v in run_cpp(tmp_path, src).split()] == [4, 2, 1, 2]


def test_the_fold_can_be_set_at_build_time(tmp_path):
    src = """
#include <cstdio>
#include "nnet_utils/nnet_narrow.h"
int main() { printf("%d %d %d\\n", nnet::mac_fold(16), nnet::mac_fold(12), nnet::mac_fold(7)); }
"""
    assert [int(v) for v in run_cpp(tmp_path, src, flags=('-DTRAINABLE_MAC_FOLD=8',)).split()] == [8, 2, 1]
