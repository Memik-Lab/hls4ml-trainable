#ifndef AUTOGRAD_PERMUTE_BACKPROP_H_
#define AUTOGRAD_PERMUTE_BACKPROP_H_

// Backward pass of Permute (hls4ml's Transpose layer), io_parallel: the gradient goes back through the permutation. The
// forward pass reads output element o from input element transfer_idx(o) (nnet_transpose.h), so
//
//   dL/dx[transfer_idx(o)] = g[o]
//
// Every input element is read by exactly one output element: nothing is added and nothing is saved from the forward pass.
// CONFIG_T is hls4ml's transpose config (dims, N, to_shape, perm_strides) plus grad_t and in_grad_t.

#include "nnet_utils/nnet_transpose.h"
#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T>
void permute_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::N], IN_GRAD_T grads_out[CONFIG_T::N]) {
    for (int o = 0; o < (int)CONFIG_T::N; o++) {
        grads_out[transfer_idx<CONFIG_T>(o)] = IN_GRAD_T(grads_in[o]);
    }
}

} // namespace nnet

#endif
