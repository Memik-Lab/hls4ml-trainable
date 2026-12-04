#ifndef AUTOGRAD_ADAGRAD_H_
#define AUTOGRAD_ADAGRAD_H_

// Adagrad in the form of keras.optimizers.Adagrad, with the batch-average gradient g and the accumulator a, which starts at
// initial_accumulator_value (Keras' default 0.1):
//
//   a <- a + g^2
//   w <- w - learning_rate g / sqrt(a + epsilon)
//
// The accumulator lives in opt_v_t of the layer's config and is set to the initial value at the first update (step 1). The
// arithmetic is done in a wide type and rounds once into the destination.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"

namespace autograd {

struct AdaGrad {
    typedef ap_fixed<96, 32, AP_RND, AP_SAT> wide_t;

    template <class CONFIG_T> struct State {
        typename CONFIG_T::opt_v_t sum_weights[n_weights_of<CONFIG_T>::value];
        typename CONFIG_T::opt_v_t sum_bias[n_bias_of<CONFIG_T>::value];

        State() {
            for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
                sum_weights[k] = 0;
            }
            for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
                sum_bias[j] = 0;
            }
        }
    };

    template <class P, class V, class G>
    static void element(P &parameter, V &accumulator, const G &grad, const wide_t &rate, const wide_t &epsilon) {
        const wide_t g = wide_t(grad);
        accumulator = V(wide_t(accumulator) + g * g);
        parameter = P(wide_t(parameter) - rate * g / fxp_sqrt(wide_t(wide_t(accumulator) + epsilon)));
    }

    template <class CONFIG_T, class W, class B, class GW, class GB, class SCALAR_T>
    static void update(State<CONFIG_T> &state, int step, W *weights, B *bias, const GW *grad_weights, const GB *grad_bias,
                       const Hyper<SCALAR_T> &hyper) {
        if (step == 1) {
            for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
                state.sum_weights[k] = hyper.initial_accumulator;
            }
            for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
                state.sum_bias[j] = hyper.initial_accumulator;
            }
        }
        const wide_t rate = wide_t(hyper.learning_rate);
        const wide_t epsilon = wide_t(hyper.epsilon);
        for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
            element(weights[k], state.sum_weights[k], grad_weights[k], rate, epsilon);
        }
        for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
            element(bias[j], state.sum_bias[j], grad_bias[j], rate, epsilon);
        }
    }
};

} // namespace autograd

#endif
