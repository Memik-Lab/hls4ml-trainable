#ifndef AUTOGRAD_RELU6_BACKPROP_H_
#define AUTOGRAD_RELU6_BACKPROP_H_

// Backward pass of ReLU6, io_parallel (the forward kernel of the Vivado backend is nnet::relu6: the input clipped to
// [0, 6]): the gradient passes where the pre-activation (the input of the layer in the forward pass of this sample, saved by
// the top function) is strictly between 0 and 6, and is zero elsewhere, as Keras' derivative (0 at both corners).
//
//   dL/dx[i] = (0 < x[i] && x[i] < 6) ? g[i] : 0
//
// CONFIG_T names n_in and the types grad_t (of g) and in_grad_t (of dL/dx; the layer below). As for ReLU the mask is read
// from the pre-activation, not from the output.

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class DATA_T>
void relu6_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                    typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::in_grad_t out_t;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        grads_out[i] = (pre_activation[i] > 0 && pre_activation[i] < 6) ? out_t(grads_in[i]) : out_t(0);
    }
}

} // namespace nnet

#endif
