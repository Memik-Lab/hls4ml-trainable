#ifndef AUTOGRAD_THRESHOLDED_RELU_BACKPROP_H_
#define AUTOGRAD_THRESHOLDED_RELU_BACKPROP_H_

// Backward pass of ThresholdedReLU (Keras' ReLU(threshold=theta)), io_parallel: the gradient passes unchanged where the
// pre-activation (the input of the layer in the forward pass of this sample, saved by the top function) is above the
// threshold and is zero elsewhere,
//
//   dL/dx[i] = (x[i] > theta) ? g[i] : 0
//
// the test of hls4ml's forward kernel (x > theta; at theta the forward gives 0, so the gradient is dropped). theta is the
// literal of the layer in the layer's parameter type (CONFIG_T::param_t, as the forward compares with it), the literal being
// CONFIG_T::threshold_theta (a member the training config adds). CONFIG_T also names n_in and the types grad_t and in_grad_t
// (of dL/dx; the layer below).

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class DATA_T>
void thresholded_relu_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                               typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in],
                               const DATA_T pre_activation[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::in_grad_t out_t;
    const typename CONFIG_T::param_t theta = CONFIG_T::threshold_theta;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        grads_out[i] = (pre_activation[i] > theta) ? out_t(grads_in[i]) : out_t(0);
    }
}

} // namespace nnet

#endif
