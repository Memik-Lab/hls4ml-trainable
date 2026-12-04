"""UTIL-TYPES: element-type and weight-layout traits shared by the kernels."""

from trainable_utils import run_cpp

SRC = """
#include <cstdio>
#include <type_traits>
#include "autograd/types.h"
#include "ap_fixed.h"

struct packet { typedef ap_fixed<8, 3> value_type; };
struct config_keras { static const int n = 1; };
struct config_transposed { static const bool weights_transposed = true; };
struct config_not_transposed { static const bool weights_transposed = false; };

typedef ap_fixed<16, 6> plain;
static_assert(std::is_same<autograd::scalar_of<plain>::type, plain>::value, "plain type is its own scalar");
static_assert(std::is_same<autograd::scalar_of<packet>::type, ap_fixed<8, 3>>::value, "packet exposes value_type");
static_assert(!autograd::weights_transposed_of<config_keras>::value, "missing member means keras order");
static_assert(autograd::weights_transposed_of<config_transposed>::value, "member true");
static_assert(!autograd::weights_transposed_of<config_not_transposed>::value, "member false");

int main() {
    // keras order (n_in, n_out): input i, output j -> i * n_out + j; transposed (n_out, n_in): j * n_in + i
    printf("%d %d\\n", autograd::mat_idx<false, 3, 4>(2, 1), autograd::mat_idx<true, 3, 4>(2, 1));
    printf("%d\\n", autograd::mat_index<config_transposed, 3, 4>(0, 3));
    printf("%d\\n", autograd::mat_index<config_keras, 3, 4>(0, 3));
}
"""


def test_traits_and_indexing(tmp_path):
    out = run_cpp(tmp_path, SRC).split()
    assert out == ['9', '5', '9', '3']
