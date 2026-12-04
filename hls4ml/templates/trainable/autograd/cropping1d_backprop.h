#ifndef AUTOGRAD_CROPPING1D_BACKPROP_H_
#define AUTOGRAD_CROPPING1D_BACKPROP_H_

// Backward pass of Cropping1D, io_parallel: the Cropping2D kernel (autograd/cropping2d_backprop.h) on the config seen as a
// config of height 1: dL/dx[iw][c] = g[iw - crop_left][c] for the positions that were kept, 0 for the cropped ones. hls4ml's
// Cropping1D has no data_format (channels last). CONFIG_T names in_width, out_width, n_chan, crop_left and the types grad_t
// and in_grad_t.

#include "autograd/cropping2d_backprop.h"

namespace nnet {

namespace cropping1d_backprop_detail {

template <class CONFIG_T> struct as_cropping2d : CONFIG_T {
    static const unsigned in_height = 1;
    static const unsigned out_height = 1;
    static const unsigned crop_top = 0;
};

} // namespace cropping1d_backprop_detail

template <class CONFIG_T, class IN_GRAD_T>
void cropping1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_width * CONFIG_T::n_chan],
                         IN_GRAD_T grads_out[CONFIG_T::in_width * CONFIG_T::n_chan]) {
    cropping2d_backpass<cropping1d_backprop_detail::as_cropping2d<CONFIG_T>>(grads_in, grads_out);
}

} // namespace nnet

#endif
