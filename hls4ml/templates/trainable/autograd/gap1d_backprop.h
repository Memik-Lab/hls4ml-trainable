#ifndef AUTOGRAD_GAP1D_BACKPROP_H_
#define AUTOGRAD_GAP1D_BACKPROP_H_

// Backward pass of GlobalAveragePooling1D, io_parallel, channels-last: every token of a channel receives the gradient of
// that channel divided by the number of tokens,
//
//   dL/dx[t][c] = g[c] / n_in
//
// (the same flat gradient with or without keepdims): the GlobalAveragePooling2D kernel (autograd/gap2d_backprop.h) on a
// config of height 1. Nothing is saved from the forward pass and nothing is updated. CONFIG_T is hls4ml's pooling config
// (n_in tokens, n_filt channels) plus grad_t, in_grad_t and grad_accum_t. Average pooling only: a global max pooling 1D has
// no kernel (the row GMP1D-BWD).

#include "autograd/gap2d_backprop.h"

namespace nnet {

namespace gap1d_backprop_detail {

// the pooling config of a sequence as the pooling config of an image one row high
template <class CONFIG_T> struct as_gap2d : CONFIG_T {
    static const unsigned in_height = 1;
    static const unsigned in_width = CONFIG_T::n_in;
};

} // namespace gap1d_backprop_detail

template <class CONFIG_T, class IN_GRAD_T>
void gap1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_filt],
                    IN_GRAD_T grads_out[CONFIG_T::n_in * CONFIG_T::n_filt]) {
    gap2d_backpass<gap1d_backprop_detail::as_gap2d<CONFIG_T>>(grads_in, grads_out);
}

} // namespace nnet

#endif
