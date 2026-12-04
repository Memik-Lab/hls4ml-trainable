#ifndef AUTOGRAD_AVGPOOL1D_BACKPROP_H_
#define AUTOGRAD_AVGPOOL1D_BACKPROP_H_

// Backward pass of AveragePooling1D, io_parallel, channels-last: the AveragePooling2D kernel (avgpool2d_backprop.h) on a
// config of height 1 (pool1d.h). The gradient of an output position is divided by the number of elements of its window and
// added to every one of them; the count is the number of taps inside the input, or pool_width when the config says
// count_pad. Nothing is saved from the forward pass and nothing is updated. CONFIG_T is the training config struct of the
// layer: hls4ml's pooling1d config plus grad_t, in_grad_t and grad_accum_t.

#include "autograd/avgpool2d_backprop.h"
#include "autograd/pool1d.h"

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T>
void avgpool1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_out * CONFIG_T::n_filt],
                        IN_GRAD_T grads_out[CONFIG_T::n_in * CONFIG_T::n_filt]) {
    avgpool2d_backpass<pool1d_detail::as_pool2d<CONFIG_T>>(grads_in, grads_out);
}

} // namespace nnet

#endif
