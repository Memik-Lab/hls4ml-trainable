#ifndef AUTOGRAD_ZEROPAD1D_BACKPROP_H_
#define AUTOGRAD_ZEROPAD1D_BACKPROP_H_

// Backward pass of ZeroPadding1D, io_parallel, channels-last: the ZeroPadding2D kernel (autograd/zeropad2d_backprop.h) on
// the config seen as a config of height 1: the padded border carries no gradient to the input, the rest is copied to the
// position it came from, dL/dx[iw][c] = g[iw + pad_left][c]. hls4ml's io_stream flow inserts a ZeroPadding1D before every
// valid 1D convolution that stands for a same-padded one, so a same-padded Conv1D, DepthwiseConv1D or SeparableConv1D that
// has a trained layer before it needs this kernel. CONFIG_T names in_width, out_width, n_chan, pad_left and the types grad_t
// and in_grad_t.

#include "autograd/zeropad2d_backprop.h"

namespace nnet {

namespace zeropad1d_backprop_detail {

template <class CONFIG_T> struct as_zeropad2d : CONFIG_T {
    static const unsigned in_height = 1;
    static const unsigned out_height = 1;
    static const unsigned pad_top = 0;
};

} // namespace zeropad1d_backprop_detail

template <class CONFIG_T, class IN_GRAD_T>
void zeropad1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_width * CONFIG_T::n_chan],
                        IN_GRAD_T grads_out[CONFIG_T::in_width * CONFIG_T::n_chan]) {
    zeropad2d_backpass<zeropad1d_backprop_detail::as_zeropad2d<CONFIG_T>>(grads_in, grads_out);
}

} // namespace nnet

#endif
