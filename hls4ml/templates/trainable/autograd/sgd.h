#ifndef AUTOGRAD_SGD_H_
#define AUTOGRAD_SGD_H_

// Plain stochastic gradient descent, as keras.optimizers.SGD without momentum, nesterov or weight decay:
//
//   w <- w - learning_rate * g
//
// The gradients are the batch average, computed by the backward kernel before the call (see optimizer.h). The product is
// exact (ap_fixed products are full precision) and rounds once, into the weight type, with that type's own rounding and
// saturation. The weights are updated element by element, in the layer's own storage order (see types.h). No pragmas:
// how the loops are scheduled is for the synthesis rows to decide.

#include "autograd/optimizer.h"

namespace autograd {

struct Sgd {
    template <class CONFIG_T> struct State {}; // no state

    template <class CONFIG_T, class W, class B, class GW, class GB, class SCALAR_T>
    static void update(State<CONFIG_T> &, int, W *weights, B *bias, const GW *grad_weights, const GB *grad_bias,
                       const Hyper<SCALAR_T> &hyper) {
        for (int k = 0; k < n_weights_of<CONFIG_T>::value; k++) {
            weights[k] = W(weights[k] - hyper.learning_rate * grad_weights[k]);
        }
        for (int j = 0; j < n_bias_of<CONFIG_T>::value; j++) {
            bias[j] = B(bias[j] - hyper.learning_rate * grad_bias[j]);
        }
    }
};

} // namespace autograd

#endif
