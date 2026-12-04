#ifndef AUTOGRAD_GMP1D_BACKPROP_H_
#define AUTOGRAD_GMP1D_BACKPROP_H_

// Backward pass of GlobalMaxPooling1D, io_parallel, channels-last: the GlobalMaxPooling2D kernel (gmp2d_backprop.h) on a
// config of height 1 (pool1d.h). The gradient of a channel goes to the positions of the input that hold its maximum, found
// again in the saved input of the forward pass; when several positions tie they share it equally, as Keras'
// GlobalMaxPooling1D (a reduce_max) does. The same flat gradient with or without keepdims. CONFIG_T is hls4ml's global
// pooling config (n_in tokens, n_filt channels) plus grad_t, in_grad_t and grad_accum_t.

#include "autograd/gmp2d_backprop.h"
#include "autograd/pool1d.h"

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T, class DATA_T>
void gmp1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_filt],
                    IN_GRAD_T grads_out[CONFIG_T::n_in * CONFIG_T::n_filt],
                    const DATA_T data_in[CONFIG_T::n_in * CONFIG_T::n_filt]) {
    gmp2d_backpass<pool1d_detail::as_global_pool2d<CONFIG_T>>(grads_in, grads_out, data_in);
}

} // namespace nnet

#endif
