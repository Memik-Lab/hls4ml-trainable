#ifndef AUTOGRAD_SMOOTH_ACTIVATION_BACKPROP_STREAM_H_
#define AUTOGRAD_SMOOTH_ACTIVATION_BACKPROP_STREAM_H_

// Backward pass of GELU and swish, io_stream: the twins of nnet::gelu_backpass and nnet::silu_backpass
// (smooth_activation_backprop.h) on streams of packets (see stream_adapter.h). The pre-activation saved from the forward
// pass is a flat array; the result is bit-identical to the io_parallel kernel because the array kernel does the work.

#include "autograd/smooth_activation_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class FUNCTION, class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void smooth_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                            const DATA_T pre_activation[CONFIG_T::n_in]) {
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_in];
    typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::n_in>(grads_in, gradient);
    smooth_backpass<FUNCTION, CONFIG_T>(gradient, input_gradient, pre_activation);
    autograd::array_to_stream<CONFIG_T::n_in>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void gelu_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                          const DATA_T pre_activation[CONFIG_T::n_in]) {
    smooth_backpass_stream<extra_activation::Gelu, CONFIG_T>(grads_in, grads_out, pre_activation);
}

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void silu_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                          const DATA_T pre_activation[CONFIG_T::n_in]) {
    smooth_backpass_stream<extra_activation::Silu, CONFIG_T>(grads_in, grads_out, pre_activation);
}

} // namespace nnet

#endif
