#ifndef AUTOGRAD_CONV_TRANSPOSE_BACKPROP_STREAM_H_
#define AUTOGRAD_CONV_TRANSPOSE_BACKPROP_STREAM_H_

// Backward pass of Conv1DTranspose and Conv2DTranspose, io_stream: the twin of nnet::conv_transpose_backpass
// (conv_transpose_backprop.h) that reads the gradient of the output from a stream of packets and writes the gradient of the
// input to one (see stream_adapter.h). The saved input of the forward pass is a flat array (the writer reads the cloned
// stream into it). The work is the array kernel's, so the two io types agree bit for bit. Where the gradient of the layer
// below is not needed, pass an autograd::NullStream.

#include "autograd/conv_transpose_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T>
void conv_transpose_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                                    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
                                    typename CONFIG_T::weight_t weights[CONFIG_T::n_buf * CONFIG_T::n_filt],
                                    typename CONFIG_T::bias_t bias[CONFIG_T::n_filt], bool apply_update,
                                    const HYPER_T &hyper) {
    const int n_in = CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan;
    const int n_out = CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    conv_transpose_backpass<CONFIG_T>(gradient, input_gradient, data_in, weights, bias, apply_update, hyper);
    autograd::array_to_stream<n_in>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T>
void conv_transpose_backpass_stream(hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &,
                                    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
                                    typename CONFIG_T::weight_t weights[CONFIG_T::n_buf * CONFIG_T::n_filt],
                                    typename CONFIG_T::bias_t bias[CONFIG_T::n_filt], bool apply_update,
                                    const HYPER_T &hyper) {
    const int n_out = CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    conv_transpose_backpass<CONFIG_T>(gradient, (char *)0, data_in, weights, bias, apply_update, hyper);
}

} // namespace nnet

#endif
