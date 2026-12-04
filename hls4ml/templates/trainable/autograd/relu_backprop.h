#ifndef AUTOGRAD_RELU_BACKPROP_H_
#define AUTOGRAD_RELU_BACKPROP_H_

// Backward pass of ReLU, io_parallel: the gradient passes where the pre-activation (the input of the layer in the forward
// pass of this sample, saved by the top function) is positive, and is zero elsewhere, as Keras' derivative (0 at x = 0).
//
//   dL/dx[i] = (x[i] > 0) ? g[i] : 0
//
// CONFIG_T names n_in and the types grad_t (of g) and in_grad_t (of dL/dx; the layer below). The mask is read from the
// pre-activation rather than from the output so that a positive value that rounds to zero in the output type still passes
// its gradient, as it does in Keras.
//
// A ReLU that saturates (QKeras' quantized_relu) has the member relu_upper, its largest output: the gradient is zero above it
// too, as QKeras' is (it is 1 at relu_upper itself and for 0 < x).

#include "autograd/types.h"
#include <ap_fixed.h>

namespace autograd {

template <class CONFIG_T, class = void> struct relu_upper_of {
    static bool within(double) { return true; }
};
template <class CONFIG_T> struct relu_upper_of<CONFIG_T, typename make_void<decltype(CONFIG_T::relu_upper)>::type> {
    static bool within(double x) { return x <= CONFIG_T::relu_upper; }
};

} // namespace autograd

namespace nnet {

template <class CONFIG_T, class DATA_T>
void relu_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                   typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::in_grad_t out_t;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        grads_out[i] = (pre_activation[i] > 0 && autograd::relu_upper_of<CONFIG_T>::within((double)pre_activation[i]))
                           ? out_t(grads_in[i])
                           : out_t(0);
    }
}

} // namespace nnet

#endif
