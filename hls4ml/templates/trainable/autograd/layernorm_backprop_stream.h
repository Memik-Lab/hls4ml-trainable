#ifndef AUTOGRAD_LAYERNORM_BACKPROP_STREAM_H_
#define AUTOGRAD_LAYERNORM_BACKPROP_STREAM_H_

// Backward pass of LayerNormalization, io_stream: the twin of nnet::layernormalization_backpass (layernorm_backprop.h) on
// streams of packets (see stream_adapter.h): the gradient of the output is read from a stream into a flat (tokens, features)
// array, the array kernel does the work, and the gradient of the input is written to a stream, so the result is
// bit-identical to io_parallel's. The saved input of the forward pass is a flat array. Where the gradient of the layer below
// is not needed, pass an autograd::NullStream.

#include "autograd/layernorm_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T>
void layernormalization_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                                        const DATA_T data_in[CONFIG_T::seq_len * CONFIG_T::n_in],
                                        typename CONFIG_T::scale_t scale[CONFIG_T::n_in],
                                        typename CONFIG_T::bias_t bias[CONFIG_T::n_in], bool apply_update,
                                        const HYPER_T &hyper) {
    const int n = CONFIG_T::seq_len * CONFIG_T::n_in;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::seq_len * CONFIG_T::n_in];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::seq_len * CONFIG_T::n_in];
    autograd::stream_to_array<n>(grads_in, gradient);
    layernormalization_backpass<CONFIG_T>(gradient, input_gradient, data_in, scale, bias, apply_update, hyper);
    autograd::array_to_stream<n>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T>
void layernormalization_backpass_stream(hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &,
                                        const DATA_T data_in[CONFIG_T::seq_len * CONFIG_T::n_in],
                                        typename CONFIG_T::scale_t scale[CONFIG_T::n_in],
                                        typename CONFIG_T::bias_t bias[CONFIG_T::n_in], bool apply_update,
                                        const HYPER_T &hyper) {
    const int n = CONFIG_T::seq_len * CONFIG_T::n_in;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::seq_len * CONFIG_T::n_in];
    autograd::stream_to_array<n>(grads_in, gradient);
    layernormalization_backpass<CONFIG_T>(gradient, (char *)0, data_in, scale, bias, apply_update, hyper);
}

} // namespace nnet

#endif
