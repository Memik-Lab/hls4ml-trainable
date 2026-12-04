#ifndef AUTOGRAD_ELU_BACKPROP_H_
#define AUTOGRAD_ELU_BACKPROP_H_

// Backward pass of ELU, io_parallel: y = x for x >= 0 and alpha (e^x - 1) below, so
//
//   dL/dx[i] = (x[i] >= 0) ? g[i] : (y[i] + alpha) g[i]
//
// (the test of hls4ml's forward kernel: at exactly 0 the slope is 1, where Keras' derivative is alpha; they agree for the
// default alpha of 1). The branch is read from the pre-activation x, the input
// of the layer in the forward pass of this sample, and the value from the output y the forward computed: its negative side
// is a table whose first bin gives y = 0 for a small negative x, which only x tells from a positive one. Both are saved by
// the top function. alpha is the literal of the layer in the layer's parameter type (CONFIG_T::param_t, as the forward
// multiplies by it), the literal being CONFIG_T::elu_alpha (a member the training config adds). CONFIG_T also names n_in and
// the types grad_t, grad_accum_t (the slope and the product are formed there) and in_grad_t (of dL/dx; the layer below).

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class DATA_T, class OUT_T>
void elu_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                  typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in],
                  const OUT_T output[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::in_grad_t out_t;
    const typename CONFIG_T::param_t alpha = CONFIG_T::elu_alpha;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        grads_out[i] = (pre_activation[i] >= 0) ? out_t(grads_in[i])
                                                : out_t(acc_t(grads_in[i]) * acc_t(acc_t(output[i]) + acc_t(alpha)));
    }
}

} // namespace nnet

#endif
