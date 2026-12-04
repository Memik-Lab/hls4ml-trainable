#ifndef AUTOGRAD_CONV1D_BACKPROP_H_
#define AUTOGRAD_CONV1D_BACKPROP_H_

// Backward pass of a Conv1D layer, io_parallel, channels-last, and the batch-end update: the Conv2D kernel
// (autograd/conv2d_backprop.h) on the Conv1D config seen as a Conv2D config of height 1. For
// y[ow][f] = b[f] + sum W[fw][c][f] x[iw][c] with iw = ow stride_width + fw - pad_left (taps outside the input read zeros)
//
//   dL/dx[iw][c]  = sum over the taps that read it of W[fw][c][f] g[ow][f]        (only when needs_input_grad)
//   dW[fw][c][f] += sum over ow of x[iw][c] g[ow][f]                              (summed over the batch)
//   db[f]        += sum over ow of g[ow][f]
//
// CONFIG_T is the training config struct of the layer: the forward config of the convolution (in_width, n_chan, filt_width,
// n_filt, stride_width, pad_left, out_width, weight_t, bias_t), the members of the training config (grad_t, in_grad_t,
// grad_accum_t, trained, needs_input_grad, batch_log2, rule_t, n_weights, n_bias, n_rows, optionally has_bias and
// weights_transposed). The weights are Keras' (filt_width, n_chan, n_filt) or, under the Resource strategy,
// (n_filt, filt_width, n_chan). Dilation is not supported. A pointwise convolution (hls4ml's PointwiseConv1D, which is what
// a Dense layer on every token of a sequence becomes) is the case filt_width = 1.

#include "autograd/conv2d_backprop.h"

namespace nnet {

namespace conv1d_backprop_detail {

// the Conv1D config as the Conv2D config of an image one row high (the taps of the missing dimension are all inside)
template <class CONFIG_T> struct as_conv2d : CONFIG_T {
    static const unsigned in_height = 1;
    static const unsigned filt_height = 1;
    static const unsigned stride_height = 1;
    static const unsigned pad_top = 0;
    static const unsigned out_height = 1;
};

} // namespace conv1d_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void conv1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_width * CONFIG_T::n_filt],
                     IN_GRAD_T grads_out[CONFIG_T::in_width * CONFIG_T::n_chan],
                     const DATA_T data_in[CONFIG_T::in_width * CONFIG_T::n_chan],
                     typename CONFIG_T::weight_t weights[CONFIG_T::filt_width * CONFIG_T::n_chan * CONFIG_T::n_filt],
                     typename CONFIG_T::bias_t biases[CONFIG_T::n_filt], bool apply_update, const HYPER_T &hyper) {
    conv2d_backpass<conv1d_backprop_detail::as_conv2d<CONFIG_T>>(grads_in, grads_out, data_in, weights, biases, apply_update,
                                                                 hyper);
}

} // namespace nnet

#endif
