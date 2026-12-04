#ifndef AUTOGRAD_SIGMOID_BACKPROP_STREAM_H_
#define AUTOGRAD_SIGMOID_BACKPROP_STREAM_H_

// Backward pass of sigmoid, io_stream: the twin of nnet::sigmoid_backpass (sigmoid_backprop.h) on streams of packets (see
// stream_adapter.h). The output saved from the forward pass is a flat array; the result is bit-identical to the io_parallel
// kernel because the array kernel does the work.

#include "autograd/stream_adapter.h"
#include "autograd/sigmoid_backprop.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void sigmoid_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                          const DATA_T output[CONFIG_T::n_in]) {
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_in];
    typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::n_in>(grads_in, gradient);
    sigmoid_backpass<CONFIG_T>(gradient, input_gradient, output);
    autograd::array_to_stream<CONFIG_T::n_in>(input_gradient, grads_out);
}

} // namespace nnet

#endif
