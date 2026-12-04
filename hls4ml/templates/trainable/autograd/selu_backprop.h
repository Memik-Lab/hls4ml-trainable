#ifndef AUTOGRAD_SELU_BACKPROP_H_
#define AUTOGRAD_SELU_BACKPROP_H_

// Backward pass of SELU, io_parallel: y = lambda x for x >= 0 and lambda alpha (e^x - 1) below, so
//
//   dL/dx[i] = (x[i] >= 0) ? lambda g[i] : (y[i] + lambda alpha) g[i]
//
// (the test of hls4ml's forward kernel, and Keras' derivative at 0 is lambda). The branch is read from the pre-activation x,
// the input of the layer in the forward pass of this sample, and the value from the output y the forward computed: hls4ml's
// forward is a table on the negative side, whose first bin gives y = 0 for a small negative x, which only x tells from a
// positive one. Both are saved by the top function. CONFIG_T names n_in and the types grad_t, grad_accum_t (the slope and
// the product are formed there) and in_grad_t (of dL/dx; the layer below).

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class DATA_T, class OUT_T>
void selu_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                   typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in],
                   const OUT_T output[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::in_grad_t out_t;
    const acc_t scale = 1.0507009873554805;
    const acc_t scale_alpha = 1.7580993408473766; // lambda alpha
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        const acc_t slope = (pre_activation[i] >= 0) ? scale : acc_t(acc_t(output[i]) + scale_alpha);
        grads_out[i] = out_t(acc_t(grads_in[i]) * slope);
    }
}

} // namespace nnet

#endif
