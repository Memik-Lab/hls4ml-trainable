"""OPT-INTERFACE: the one update call of every backward kernel, with an (empty) per-row post-update hook."""

from trainable_utils import run_cpp

SRC = r"""
#include <cstdio>
#include <vector>
#include "ap_fixed.h"
#include "autograd/types.h"
#include "autograd/optimizer.h"

struct config { static const int n_in = 3; static const int n_out = 2; };
typedef ap_fixed<43, 3, AP_RND, AP_SAT> opt_scalar_t;

// a rule for the test: w -= lr * g, and it keeps one float per weight as its "state"
struct Plain {
    template <class CONFIG_T> struct State { float seen[CONFIG_T::n_in * CONFIG_T::n_out]; };
    template <class CONFIG_T, class S, class W, class B, class GW, class GB>
    static void update(State<CONFIG_T> &state, int step, W *w, B *b, const GW *gw, const GB *gb,
                       const autograd::Hyper<S> &hp) {
        for (int i = 0; i < CONFIG_T::n_in; i++)
            for (int j = 0; j < CONFIG_T::n_out; j++) {
                const int k = autograd::mat_index<CONFIG_T, CONFIG_T::n_in, CONFIG_T::n_out>(i, j);
                w[k] = w[k] - (W)((double)hp.learning_rate * (double)gw[k]);
                state.seen[k] = (float)step;
            }
        for (int j = 0; j < CONFIG_T::n_out; j++) b[j] = b[j] - (B)((double)hp.learning_rate * (double)gb[j]);
    }
};

std::vector<int> rows_seen;
std::vector<double> first_weight_when_hook_ran;
struct Recorder {
    template <class CONFIG_T, class W, class B> static void row(int j, W *w, B *b) {
        rows_seen.push_back(j);
        first_weight_when_hook_ran.push_back((double)w[0]);
    }
};

int main() {
    typedef ap_fixed<32, 8> w_t;
    w_t w[6] = {1, 2, 3, 4, 5, 6};
    w_t b[2] = {10, 20};
    w_t gw[6] = {1, 1, 1, 1, 1, 1};
    w_t gb[2] = {2, 2};
    autograd::Hyper<opt_scalar_t> hp;
    hp.learning_rate = 0.125;

    autograd::Optimizer<Plain, config> plain;  // default hook: does nothing
    plain.update(w, b, gw, gb, hp);
    plain.update(w, b, gw, gb, hp);
    printf("step %d state %.0f\n", plain.step, plain.state.seen[0]);
    printf("w0 %.4f w5 %.4f b0 %.4f\n", (double)w[0], (double)w[5], (double)b[0]);
    printf("lr %.6f one_minus_beta_can_be_one %d\n", (double)hp.learning_rate, (int)(opt_scalar_t(1) == 1));

    autograd::Optimizer<Plain, config, Recorder> hooked;
    hooked.update(w, b, gw, gb, hp);
    printf("hook rows");
    for (size_t r = 0; r < rows_seen.size(); r++) printf(" %d", rows_seen[r]);
    printf("\nweight0 seen by the hook %.4f\n", first_weight_when_hook_ran[0]);
    printf("state bytes ok %d\n", (int)(sizeof(plain.state) >= 6 * sizeof(float)));
}
"""


def test_the_interface_counts_steps_updates_and_calls_the_hook_after_the_rule(tmp_path):
    lines = run_cpp(tmp_path, SRC).splitlines()
    assert lines[0] == 'step 2 state 2'
    # two updates of -0.125 * 1 (weights) and -0.125 * 2 (bias)
    assert lines[1] == 'w0 0.7500 w5 5.7500 b0 9.5000'
    assert lines[2] == 'lr 0.125000 one_minus_beta_can_be_one 1'
    assert lines[3] == 'hook rows 0 1', 'the hook runs once per output row, in order, after the rule'
    assert lines[4] == 'weight0 seen by the hook 0.6250', 'it sees the already updated weights (0.75 - 0.125)'
    assert lines[5] == 'state bytes ok 1'
