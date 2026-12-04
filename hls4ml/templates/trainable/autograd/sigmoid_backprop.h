#ifndef AUTOGRAD_SIGMOID_BACKPROP_H_
#define AUTOGRAD_SIGMOID_BACKPROP_H_

// Backward pass of sigmoid, io_parallel: the gradient is multiplied by the derivative of sigmoid written with its output,
//
//   dL/dx[i] = g[i] y[i] (1 - y[i])
//
// where y is the output of the layer in the forward pass of this sample (saved by the top function): the value the model
// computed, so the backward reads no table of its own and agrees with whatever table the forward used. CONFIG_T names n_in
// and the types grad_t (of g), grad_accum_t (in which the slope and the product are formed) and in_grad_t (of dL/dx; the
// layer below). A sigmoid that is the output of a model trained with a binary cross-entropy is not a step of the backward:
// the loss (losses/binary_crossentropy.h) is fused with it and writes the gradient for the layer below.

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class DATA_T>
void sigmoid_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                      typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T output[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::in_grad_t out_t;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        const acc_t y = acc_t(output[i]);
        const acc_t slope = acc_t(y * (acc_t(1) - y));
        grads_out[i] = out_t(acc_t(grads_in[i]) * slope);
    }
}

} // namespace nnet

#endif
