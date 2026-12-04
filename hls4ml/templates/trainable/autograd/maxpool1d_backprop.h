#ifndef AUTOGRAD_MAXPOOL1D_BACKPROP_H_
#define AUTOGRAD_MAXPOOL1D_BACKPROP_H_

// Backward pass of MaxPooling1D, io_parallel, channels-last: the MaxPooling2D kernel (maxpool2d_backprop.h) on a config of
// height 1 (pool1d.h). The gradient of an output position goes to the input position that holds the maximum of its window,
// found again in the saved input of the forward pass (the first maximum when there is a tie, as Keras does); windows that
// overlap add their gradients, and taps in the padding are never the maximum. CONFIG_T is the training config struct of the
// layer: hls4ml's pooling1d config (n_in, n_out, n_filt, pool_width, stride_width, pad_left) plus grad_t, in_grad_t and
// grad_accum_t.

#include "autograd/maxpool2d_backprop.h"
#include "autograd/pool1d.h"

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T, class DATA_T>
void maxpool1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_out * CONFIG_T::n_filt],
                        IN_GRAD_T grads_out[CONFIG_T::n_in * CONFIG_T::n_filt],
                        const DATA_T data_in[CONFIG_T::n_in * CONFIG_T::n_filt]) {
    maxpool2d_backpass<pool1d_detail::as_pool2d<CONFIG_T>>(grads_in, grads_out, data_in);
}

} // namespace nnet

#endif
