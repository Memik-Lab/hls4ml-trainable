#ifndef AUTOGRAD_RMSPROP_H_
#define AUTOGRAD_RMSPROP_H_

// RMSprop in the form of keras.optimizers.RMSprop (not centered), with the batch-average gradient g:
//
//   v   <- rho v + (1 - rho) g^2
//   inc =  learning_rate g / sqrt(v + epsilon)           (epsilon INSIDE the square root, unlike Adam)
//   w   <- w - inc                                       (momentum = 0)
//   m   <- momentum m + inc;  w <- w - m                 (momentum > 0)
//
// The average of g^2 lives in opt_v_t (it holds g^2, like Adam's second moment: give it many fractional bits), the momentum
// buffer in opt_m_t. The arithmetic is done in a wide type and rounds once into the destination.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"

namespace autograd {

struct RmsProp {
    typedef ap_fixed<96, 32, AP_RND, AP_SAT> wide_t;

    template <class CONFIG_T> struct State {
        typename CONFIG_T::opt_v_t v_weights[n_weights_of<CONFIG_T>::value];
        typename CONFIG_T::opt_m_t m_weights[n_weights_of<CONFIG_T>::value];
        typename CONFIG_T::opt_v_t v_bias[n_bias_of<CONFIG_T>::value];
        typename CONFIG_T::opt_m_t m_bias[n_bias_of<CONFIG_T>::value];

        State() {
            for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
                v_weights[k] = 0;
                m_weights[k] = 0;
            }
            for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
                v_bias[j] = 0;
                m_bias[j] = 0;
            }
        }
    };

    template <class P, class V, class M, class G>
    static void element(P &parameter, V &average, M &buffer, const G &grad, const wide_t &rate, const wide_t &rho,
                        const wide_t &one_minus_rho, const wide_t &epsilon, const wide_t &momentum, bool use_momentum) {
        const wide_t g = wide_t(grad);
        average = V(wide_t(average) * rho + one_minus_rho * (g * g));
        const wide_t increment = rate * g / fxp_sqrt(wide_t(wide_t(average) + epsilon));
        if (use_momentum) {
            buffer = M(wide_t(buffer) * momentum + increment);
            parameter = P(wide_t(parameter) - wide_t(buffer));
        } else {
            parameter = P(wide_t(parameter) - increment);
        }
    }

    template <class CONFIG_T, class W, class B, class GW, class GB, class SCALAR_T>
    static void update(State<CONFIG_T> &state, int, W *weights, B *bias, const GW *grad_weights, const GB *grad_bias,
                       const Hyper<SCALAR_T> &hyper) {
        const wide_t rate = wide_t(hyper.learning_rate);
        const wide_t rho = wide_t(hyper.rho);
        const wide_t one_minus_rho = wide_t(wide_t(1) - rho);
        const wide_t epsilon = wide_t(hyper.epsilon);
        const wide_t momentum = wide_t(hyper.momentum);
        const bool use_momentum = hyper.momentum > 0;
        for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
            element(weights[k], state.v_weights[k], state.m_weights[k], grad_weights[k], rate, rho, one_minus_rho, epsilon,
                    momentum, use_momentum);
        }
        for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
            element(bias[j], state.v_bias[j], state.m_bias[j], grad_bias[j], rate, rho, one_minus_rho, epsilon, momentum,
                    use_momentum);
        }
    }
};

} // namespace autograd

#endif
