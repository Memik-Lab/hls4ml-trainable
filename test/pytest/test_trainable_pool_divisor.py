"""The backward of average pooling divides by the size of the window in a type of its own: converted into the accumulator
type, a window of 9 in a type of 3 integer bits saturated to 3.99 (or wrapped to 1, and a window of 5 to -3)."""

import numpy as np
import pytest
from test_trainable_maxpool2d_bwd import WIDE, _geometry
from trainable_utils import run_cpp


def _run(tmp_path, kernel, accumulator, geometry, g, count_pad=False):
    n_in = geometry['in_height'] * geometry['in_width'] * geometry['n_filt']
    n_out = (
        geometry['out_height'] * geometry['out_width'] * geometry['n_filt'] if kernel == 'avgpool' else geometry['n_filt']
    )
    fields = ''.join(f'    static const unsigned {key} = {value};\n' for key, value in geometry.items())
    values = ', '.join(repr(float(v)) for v in g)
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/{'avgpool2d' if kernel == 'avgpool' else 'gap2d'}_backprop.h"
struct cfg {{
{fields}    static const bool count_pad = {str(count_pad).lower()};
    typedef {WIDE} grad_t;
    typedef {WIDE} in_grad_t;
    typedef {accumulator} grad_accum_t;
}};
int main() {{
    double g_in[{n_out}] = {{{values}}};
    cfg::grad_t gy[{n_out}];
    cfg::in_grad_t gx[{n_in}];
    for (int j = 0; j < {n_out}; j++) gy[j] = g_in[j];
    nnet::{'avgpool2d' if kernel == 'avgpool' else 'gap2d'}_backpass<cfg>(gy, gx);
    for (int i = 0; i < {n_in}; i++) printf("%.17g ", (double)gx[i]);
    printf("\\n");
}}
"""
    return np.array(run_cpp(tmp_path, source).split(), dtype=float)


NARROW = ['ap_fixed<48,3,AP_RND,AP_SAT>', 'ap_fixed<48,3>']  # 3 integer bits: saturating and wrapping


@pytest.mark.parametrize('accumulator', NARROW, ids=['saturating', 'wrapping'])
@pytest.mark.parametrize('pool', [(3, 3), (1, 5), (4, 4)], ids=['9', '5', '16'])
def test_the_window_divides_in_a_type_that_holds_its_size(tmp_path, accumulator, pool):
    geometry = _geometry(height=pool[0] * 2, width=pool[1] * 2, channels=2, pool=pool)
    g = np.round(np.random.default_rng(0).uniform(-1, 1, geometry['out_height'] * geometry['out_width'] * 2) * 64) / 64
    got = _run(tmp_path, 'avgpool', accumulator, geometry, g)
    expected = np.zeros(geometry['in_height'] * geometry['in_width'] * 2)
    count = pool[0] * pool[1]
    for oh in range(geometry['out_height']):
        for ow in range(geometry['out_width']):
            for c in range(2):
                for ph in range(pool[0]):
                    for pw in range(pool[1]):
                        ih, iw = oh * pool[0] + ph, ow * pool[1] + pw
                        expected[(ih * geometry['in_width'] + iw) * 2 + c] += (
                            g[(oh * geometry['out_width'] + ow) * 2 + c] / count
                        )
    np.testing.assert_allclose(got, expected, atol=1e-9)


@pytest.mark.parametrize('accumulator', NARROW, ids=['saturating', 'wrapping'])
@pytest.mark.parametrize('side', [3, 5], ids=['9 pixels', '25 pixels'])
def test_global_average_pooling_divides_in_a_type_that_holds_the_pixel_count(tmp_path, accumulator, side):
    geometry = {'in_height': side, 'in_width': side, 'n_filt': 2}
    g = np.array([0.75, -0.5])
    got = _run(tmp_path, 'gap', accumulator, geometry, g).reshape(side * side, 2)
    np.testing.assert_allclose(got, np.tile(g / (side * side), (side * side, 1)), atol=1e-9)


@pytest.mark.parametrize(
    'accumulator, tolerance',
    [('ap_fixed<48,16,AP_RND,AP_SAT>', 1e-9), ('ap_fixed<32,12>', 2.0**-19)],
    ids=['48-bit', '32-bit'],
)
def test_a_wide_accumulator_gives_the_quotient_to_its_step(tmp_path, accumulator, tolerance):
    """Where the old conversion did not overflow the result is the same: the quotient, to the accumulator's step."""
    geometry = _geometry(height=3, width=3, channels=1, pool=(3, 3))
    got = _run(tmp_path, 'avgpool', accumulator, geometry, np.array([0.7]))
    np.testing.assert_allclose(got, np.full(9, 0.7 / 9), atol=tolerance)


@pytest.mark.parametrize(
    'accumulator', ['ap_fixed<32,12>', 'ap_fixed<18,6,AP_RND,AP_SAT>', 'ap_fixed<24,8,AP_RND_CONV,AP_SAT_SYM>']
)
def test_the_quotient_is_the_old_one_where_the_accumulator_holds_the_count(tmp_path, accumulator):
    """The divisor type only widens the integer part: the quotient is bit for bit ``acc_t(acc_t(g) / acc_t(count))``."""
    source = f"""
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/divisor.h"
typedef {accumulator} acc_t;
int main() {{
    int differences = 0, cases = 0;
    for (int count = 1; count <= 25; count++) {{
        for (int i = -2000; i <= 2000; i += 7) {{
            acc_t g = i * 0.0137;
            acc_t old_way = acc_t(g / acc_t(count));
            acc_t new_way = acc_t(g / autograd::divisor_of<acc_t, 25>::type(count));
            differences += old_way != new_way;
            cases++;
        }}
    }}
    printf("%d %d\\n", differences, cases);
}}
"""
    differences, cases = (int(value) for value in run_cpp(tmp_path, source).split())
    assert cases > 5000
    assert differences == 0
