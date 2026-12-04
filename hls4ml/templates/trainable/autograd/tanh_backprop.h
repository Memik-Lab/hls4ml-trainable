#ifndef AUTOGRAD_TANH_BACKPROP_H_
#define AUTOGRAD_TANH_BACKPROP_H_

// Backward pass of tanh, io_parallel: the gradient is multiplied by the derivative of tanh written with its output,
//
//   dL/dx[i] = g[i] (1 - y[i]^2)
//
// where y is the output of the layer in the forward pass of this sample (saved by the top function): the value the model
// computed, so the backward reads no table of its own and agrees with whatever table the forward used. CONFIG_T names n_in
// and the types grad_t (of g), grad_accum_t (in which the slope and the product are formed) and in_grad_t (of dL/dx; the
// layer below).

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class DATA_T>
void tanh_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                   typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T output[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::in_grad_t out_t;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        const DATA_T y = output[i];
        const acc_t slope = acc_t(1) - acc_t(y * y);
        grads_out[i] = out_t(acc_t(grads_in[i]) * slope);
    }
}

} // namespace nnet

#endif
