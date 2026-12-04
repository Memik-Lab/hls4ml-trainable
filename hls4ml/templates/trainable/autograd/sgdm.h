#ifndef AUTOGRAD_SGDM_H_
#define AUTOGRAD_SGDM_H_

// SGD with momentum, in the form of keras.optimizers.SGD(momentum=m, nesterov=bool). With the velocity v of every parameter
// and the batch-average gradient g:
//
//   v <- m v - learning_rate g
//   w <- w + v                                  (plain momentum)
//   w <- w + m v - learning_rate g              (Nesterov, with the updated v)
//
// The velocity lives in opt_m_t of the layer's config. The arithmetic is done in a wide type and rounds once into the
// destination, with that type's own rounding and saturation.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"

namespace autograd {

template <bool NESTEROV> struct Sgdm {
    typedef ap_fixed<96, 32, AP_RND, AP_SAT> wide_t;

    template <class CONFIG_T> struct State {
        typename CONFIG_T::opt_m_t v_weights[n_weights_of<CONFIG_T>::value];
        typename CONFIG_T::opt_m_t v_bias[n_bias_of<CONFIG_T>::value];

        State() {
            for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
                v_weights[k] = 0;
            }
            for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
                v_bias[j] = 0;
            }
        }
    };

    template <class P, class V, class G>
    static void element(P &parameter, V &velocity, const G &grad, const wide_t &rate, const wide_t &momentum) {
        const wide_t step = rate * wide_t(grad);
        velocity = V(wide_t(velocity) * momentum - step);
        if (NESTEROV) {
            parameter = P(wide_t(parameter) + wide_t(velocity) * momentum - step);
        } else {
            parameter = P(wide_t(parameter) + wide_t(velocity));
        }
    }

    template <class CONFIG_T, class W, class B, class GW, class GB, class SCALAR_T>
    static void update(State<CONFIG_T> &state, int, W *weights, B *bias, const GW *grad_weights, const GB *grad_bias,
                       const Hyper<SCALAR_T> &hyper) {
        const wide_t rate = wide_t(hyper.learning_rate);
        const wide_t momentum = wide_t(hyper.momentum);
        for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
            element(weights[k], state.v_weights[k], grad_weights[k], rate, momentum);
        }
        for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
            element(bias[j], state.v_bias[j], grad_bias[j], rate, momentum);
        }
    }
};

} // namespace autograd

#endif
