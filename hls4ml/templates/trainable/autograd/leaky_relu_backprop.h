#ifndef AUTOGRAD_LEAKY_RELU_BACKPROP_H_
#define AUTOGRAD_LEAKY_RELU_BACKPROP_H_

// Backward pass of LeakyReLU, io_parallel: the gradient passes unchanged where the pre-activation (the input of the layer in
// the forward pass of this sample, saved by the top function) is positive and is scaled by the slope elsewhere,
//
//   dL/dx[i] = (x[i] > 0) ? g[i] : alpha g[i]
//
// the test of hls4ml's forward kernel (x > 0) and the derivative of Keras' LeakyReLU (alpha at 0). The slope is the one the
// forward multiplies by: the literal of the layer in the layer's parameter type (CONFIG_T::param_t, from hls4ml's config),
// the literal being CONFIG_T::leaky_alpha (a member the training config adds). CONFIG_T also names n_in and the types
// grad_t, grad_accum_t (the product is formed there) and in_grad_t (of dL/dx; the layer below).

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class DATA_T>
void leaky_relu_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                         typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in],
                         const DATA_T pre_activation[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::in_grad_t out_t;
    const typename CONFIG_T::param_t alpha = CONFIG_T::leaky_alpha;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        grads_out[i] = (pre_activation[i] > 0) ? out_t(grads_in[i]) : out_t(acc_t(grads_in[i]) * acc_t(alpha));
    }
}

} // namespace nnet

#endif
