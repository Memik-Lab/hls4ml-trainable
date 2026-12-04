#ifndef AUTOGRAD_DEPTHWISE_CONV2D_BACKPROP_STREAM_H_
#define AUTOGRAD_DEPTHWISE_CONV2D_BACKPROP_STREAM_H_

// Backward pass of a DepthwiseConv2D layer, io_stream: the twin of nnet::depthwise_conv2d_backpass
// (depthwise_conv2d_backprop.h) on streams of packets (see stream_adapter.h). The gradient of the output is read from a
// stream into a flat (height, width, channel) array, the array kernel does the work, and the gradient of the input is
// written to a stream, so the result is bit-identical to io_parallel's. The saved input of the forward pass is a flat array.
// Where the gradient of the layer below is not needed, pass an autograd::NullStream.

#include "autograd/depthwise_conv2d_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T>
void depthwise_conv2d_backpass_stream(
    hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    typename CONFIG_T::weight_t weights[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan],
    typename CONFIG_T::bias_t biases[CONFIG_T::n_chan], bool apply_update, const HYPER_T &hyper) {
    const int n_in = CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan;
    const int n_out = CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    depthwise_conv2d_backpass<CONFIG_T>(gradient, input_gradient, data_in, weights, biases, apply_update, hyper);
    autograd::array_to_stream<n_in>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T>
void depthwise_conv2d_backpass_stream(
    hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &,
    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    typename CONFIG_T::weight_t weights[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan],
    typename CONFIG_T::bias_t biases[CONFIG_T::n_chan], bool apply_update, const HYPER_T &hyper) {
    const int n_out = CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    depthwise_conv2d_backpass<CONFIG_T>(gradient, (char *)0, data_in, weights, biases, apply_update, hyper);
}

} // namespace nnet

#endif
