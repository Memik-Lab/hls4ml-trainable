#ifndef AUTOGRAD_DEPTHWISE_CONV1D_BACKPROP_H_
#define AUTOGRAD_DEPTHWISE_CONV1D_BACKPROP_H_

// Backward pass of a DepthwiseConv1D layer (depth multiplier 1, channels-last), io_parallel, and the batch-end update: the
// DepthwiseConv2D kernel (autograd/depthwise_conv2d_backprop.h) on the Conv1D-style config seen as a config of height 1.
// One filter per channel, y[ow][c] = b[c] + sum_fw x[iw][c] w[fw][c] with iw = ow stride_width + fw - pad_left; a weight
// lives at fw * n_chan + c. CONFIG_T is the training config struct of the layer: the forward config (in_width, n_chan,
// filt_width, stride_width, pad_left, out_width, weight_t, bias_t) plus the members of the training config, as for the
// 2D kernel. Dilation is not supported.

#include "autograd/depthwise_conv2d_backprop.h"

namespace nnet {

namespace depthwise_conv1d_backprop_detail {

// the 1D config as the config of an image one row high (the taps of the missing dimension are all inside)
template <class CONFIG_T> struct as_depthwise2d : CONFIG_T {
    static const unsigned in_height = 1;
    static const unsigned filt_height = 1;
    static const unsigned stride_height = 1;
    static const unsigned pad_top = 0;
    static const unsigned out_height = 1;
};

} // namespace depthwise_conv1d_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void depthwise_conv1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_width * CONFIG_T::n_chan],
                               IN_GRAD_T grads_out[CONFIG_T::in_width * CONFIG_T::n_chan],
                               const DATA_T data_in[CONFIG_T::in_width * CONFIG_T::n_chan],
                               typename CONFIG_T::weight_t weights[CONFIG_T::filt_width * CONFIG_T::n_chan],
                               typename CONFIG_T::bias_t biases[CONFIG_T::n_chan], bool apply_update, const HYPER_T &hyper) {
    depthwise_conv2d_backpass<depthwise_conv1d_backprop_detail::as_depthwise2d<CONFIG_T>>(
        grads_in, grads_out, data_in, weights, biases, apply_update, hyper);
}

} // namespace nnet

#endif
