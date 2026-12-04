#ifndef AUTOGRAD_CONV1D_BACKPROP_STREAM_H_
#define AUTOGRAD_CONV1D_BACKPROP_STREAM_H_

// Backward pass of a Conv1D layer, io_stream: the twin of nnet::conv1d_backpass (conv1d_backprop.h) on streams of packets
// (the channels of a position per packet in the forward pass; see stream_adapter.h): the Conv2D twin
// (conv2d_backprop_stream.h) on the Conv1D config seen as a Conv2D config of height 1, bit-identical to io_parallel. Where
// the gradient of the layer below is not needed, pass an autograd::NullStream.

#include "autograd/conv1d_backprop.h"
#include "autograd/conv2d_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T>
void conv1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                            const DATA_T data_in[CONFIG_T::in_width * CONFIG_T::n_chan],
                            typename CONFIG_T::weight_t weights[CONFIG_T::filt_width * CONFIG_T::n_chan * CONFIG_T::n_filt],
                            typename CONFIG_T::bias_t biases[CONFIG_T::n_filt], bool apply_update, const HYPER_T &hyper) {
    conv2d_backpass_stream<conv1d_backprop_detail::as_conv2d<CONFIG_T>>(grads_in, grads_out, data_in, weights, biases,
                                                                        apply_update, hyper);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T>
void conv1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &no_gradient,
                            const DATA_T data_in[CONFIG_T::in_width * CONFIG_T::n_chan],
                            typename CONFIG_T::weight_t weights[CONFIG_T::filt_width * CONFIG_T::n_chan * CONFIG_T::n_filt],
                            typename CONFIG_T::bias_t biases[CONFIG_T::n_filt], bool apply_update, const HYPER_T &hyper) {
    conv2d_backpass_stream<conv1d_backprop_detail::as_conv2d<CONFIG_T>>(grads_in, no_gradient, data_in, weights, biases,
                                                                        apply_update, hyper);
}

} // namespace nnet

#endif
