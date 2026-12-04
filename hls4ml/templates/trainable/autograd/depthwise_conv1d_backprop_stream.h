#ifndef AUTOGRAD_DEPTHWISE_CONV1D_BACKPROP_STREAM_H_
#define AUTOGRAD_DEPTHWISE_CONV1D_BACKPROP_STREAM_H_

// Backward pass of a DepthwiseConv1D layer, io_stream: the twin of nnet::depthwise_conv1d_backpass
// (depthwise_conv1d_backprop.h) on streams of packets (see stream_adapter.h): the DepthwiseConv2D twin on the 1D config seen
// as a config of height 1, bit-identical to io_parallel. Where the gradient of the layer below is not needed, pass an
// autograd::NullStream.

#include "autograd/depthwise_conv1d_backprop.h"
#include "autograd/depthwise_conv2d_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T>
void depthwise_conv1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                                      const DATA_T data_in[CONFIG_T::in_width * CONFIG_T::n_chan],
                                      typename CONFIG_T::weight_t weights[CONFIG_T::filt_width * CONFIG_T::n_chan],
                                      typename CONFIG_T::bias_t biases[CONFIG_T::n_chan], bool apply_update,
                                      const HYPER_T &hyper) {
    depthwise_conv2d_backpass_stream<depthwise_conv1d_backprop_detail::as_depthwise2d<CONFIG_T>>(
        grads_in, grads_out, data_in, weights, biases, apply_update, hyper);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T>
void depthwise_conv1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &no_gradient,
                                      const DATA_T data_in[CONFIG_T::in_width * CONFIG_T::n_chan],
                                      typename CONFIG_T::weight_t weights[CONFIG_T::filt_width * CONFIG_T::n_chan],
                                      typename CONFIG_T::bias_t biases[CONFIG_T::n_chan], bool apply_update,
                                      const HYPER_T &hyper) {
    depthwise_conv2d_backpass_stream<depthwise_conv1d_backprop_detail::as_depthwise2d<CONFIG_T>>(
        grads_in, no_gradient, data_in, weights, biases, apply_update, hyper);
}

} // namespace nnet

#endif
