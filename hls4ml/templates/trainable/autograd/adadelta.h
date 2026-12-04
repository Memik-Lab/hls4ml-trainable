#ifndef AUTOGRAD_ADADELTA_H_
#define AUTOGRAD_ADADELTA_H_

// Adadelta in the form of keras.optimizers.Adadelta. With the batch-average gradient g, the running averages a of g^2 and d
// of the squared updates, and rms(x) = sqrt(x + epsilon):
//
//   a     <- rho a + (1 - rho) g^2
//   delta =  - rms(d) g / rms(a)
//   d     <- rho d + (1 - rho) delta^2
//   w     <- w + learning_rate delta
//
// (Keras' default learning rate is 0.001, the paper's is 1.0: it is a setting like any other here.) Both averages live in
// opt_v_t of the layer's config. The arithmetic is done in a wide type and rounds once into the destination.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"

namespace autograd {

struct AdaDelta {
    typedef ap_fixed<96, 32, AP_RND, AP_SAT> wide_t;

    template <class CONFIG_T> struct State {
        typename CONFIG_T::opt_v_t grad_weights[n_weights_of<CONFIG_T>::value];
        typename CONFIG_T::opt_v_t delta_weights[n_weights_of<CONFIG_T>::value];
        typename CONFIG_T::opt_v_t grad_bias[n_bias_of<CONFIG_T>::value];
        typename CONFIG_T::opt_v_t delta_bias[n_bias_of<CONFIG_T>::value];

        State() {
            for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
                grad_weights[k] = 0;
                delta_weights[k] = 0;
            }
            for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
                grad_bias[j] = 0;
                delta_bias[j] = 0;
            }
        }
    };

    template <class P, class V, class G>
    static void element(P &parameter, V &grad_average, V &delta_average, const G &grad, const wide_t &rate,
                        const wide_t &rho, const wide_t &one_minus_rho, const wide_t &epsilon) {
        const wide_t g = wide_t(grad);
        grad_average = V(wide_t(grad_average) * rho + one_minus_rho * (g * g));
        const wide_t delta =
            -(fxp_sqrt(wide_t(wide_t(delta_average) + epsilon)) * g) / fxp_sqrt(wide_t(wide_t(grad_average) + epsilon));
        delta_average = V(wide_t(delta_average) * rho + one_minus_rho * (delta * delta));
        parameter = P(wide_t(parameter) + rate * delta);
    }

    template <class CONFIG_T, class W, class B, class GW, class GB, class SCALAR_T>
    static void update(State<CONFIG_T> &state, int, W *weights, B *bias, const GW *grad_weights, const GB *grad_bias,
                       const Hyper<SCALAR_T> &hyper) {
        const wide_t rate = wide_t(hyper.learning_rate);
        const wide_t rho = wide_t(hyper.rho);
        const wide_t one_minus_rho = wide_t(wide_t(1) - rho);
        const wide_t epsilon = wide_t(hyper.epsilon);
        for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
            element(weights[k], state.grad_weights[k], state.delta_weights[k], grad_weights[k], rate, rho, one_minus_rho,
                    epsilon);
        }
        for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
            element(bias[j], state.grad_bias[j], state.delta_bias[j], grad_bias[j], rate, rho, one_minus_rho, epsilon);
        }
    }
};

} // namespace autograd

#endif
