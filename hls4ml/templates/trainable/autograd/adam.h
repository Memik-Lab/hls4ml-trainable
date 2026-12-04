#ifndef AUTOGRAD_ADAM_H_
#define AUTOGRAD_ADAM_H_

// Adam in the form of keras.optimizers.Adam (Keras is the oracle of the firmware). At step t, for every weight with
// gradient g (the batch average, see optimizer.h):
//
//   m <- m + (g - m) (1 - beta_1)
//   v <- v + (g^2 - v) (1 - beta_2)
//   w <- w - alpha_t m / (sqrt(v) + epsilon)         alpha_t = learning_rate sqrt(1 - beta_2^t) / (1 - beta_1^t)
//
// The bias correction is folded into alpha_t, and epsilon is added to the square root of the UNcorrected second moment
// ("epsilon hat" form): this is Keras' form and differs from Algorithm 1 of the paper, where epsilon follows the corrected
// moment; the two agree when epsilon is small against sqrt(v). The powers beta^t are kept by recurrence, one multiplication
// per step.
//
// The moments live in the types opt_m_t and opt_v_t of the layer's config (the second moment needs many bits: it holds g^2).
// All arithmetic is done in a wide type and rounds once into the destination, with that type's own rounding and saturation.
// The hyper-parameters are held in the type derived from the configuration (opt_scalar_t), which can hold 1 - beta exactly.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"

namespace autograd {

struct Adam {
    typedef ap_fixed<96, 32, AP_RND, AP_SAT> wide_t;

    template <class CONFIG_T> struct State {
        typename CONFIG_T::opt_m_t m_weights[n_weights_of<CONFIG_T>::value];
        typename CONFIG_T::opt_v_t v_weights[n_weights_of<CONFIG_T>::value];
        typename CONFIG_T::opt_m_t m_bias[n_bias_of<CONFIG_T>::value];
        typename CONFIG_T::opt_v_t v_bias[n_bias_of<CONFIG_T>::value];
        wide_t beta_1_power;
        wide_t beta_2_power;

        State() : beta_1_power(1), beta_2_power(1) {
            for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
                m_weights[k] = 0;
                v_weights[k] = 0;
            }
            for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
                m_bias[j] = 0;
                v_bias[j] = 0;
            }
        }
    };

    // one parameter: its moments and its update
    template <class W, class M, class V, class G>
    static void element(W &weight, M &m, V &v, const G &grad, const wide_t &alpha, const wide_t &one_minus_beta_1,
                        const wide_t &one_minus_beta_2, const wide_t &epsilon) {
        const wide_t g = wide_t(grad);
        m = M(wide_t(m) + (g - wide_t(m)) * one_minus_beta_1);
        v = V(wide_t(v) + (g * g - wide_t(v)) * one_minus_beta_2);
        const wide_t denominator = fxp_sqrt(wide_t(v)) + epsilon;
        weight = W(wide_t(weight) - alpha * wide_t(m) / denominator);
    }

    template <class CONFIG_T, class W, class B, class GW, class GB, class SCALAR_T>
    static void update(State<CONFIG_T> &state, int, W *weights, B *bias, const GW *grad_weights, const GB *grad_bias,
                       const Hyper<SCALAR_T> &hyper) {
        const wide_t one = 1;
        state.beta_1_power = wide_t(state.beta_1_power * wide_t(hyper.beta_1));
        state.beta_2_power = wide_t(state.beta_2_power * wide_t(hyper.beta_2));
        const wide_t alpha = wide_t(wide_t(hyper.learning_rate) * fxp_sqrt(wide_t(one - state.beta_2_power)) /
                                    wide_t(one - state.beta_1_power));
        const wide_t one_minus_beta_1 = wide_t(one - wide_t(hyper.beta_1));
        const wide_t one_minus_beta_2 = wide_t(one - wide_t(hyper.beta_2));
        const wide_t epsilon = wide_t(hyper.epsilon);

        for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
            element(weights[k], state.m_weights[k], state.v_weights[k], grad_weights[k], alpha, one_minus_beta_1,
                    one_minus_beta_2, epsilon);
        }
        for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
            element(bias[j], state.m_bias[j], state.v_bias[j], grad_bias[j], alpha, one_minus_beta_1, one_minus_beta_2,
                    epsilon);
        }
    }
};

} // namespace autograd

#endif
