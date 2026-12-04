#ifndef AUTOGRAD_RELU6_BACKPROP_STREAM_H_
#define AUTOGRAD_RELU6_BACKPROP_STREAM_H_

// Backward pass of ReLU6, io_stream: the twin of nnet::relu6_backpass (relu6_backprop.h) on streams of packets (see
// stream_adapter.h). The pre-activation saved from the forward pass is a flat array; the result is bit-identical to the
// io_parallel kernel because the array kernel does the work.

#include "autograd/relu6_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void relu6_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                           const DATA_T pre_activation[CONFIG_T::n_in]) {
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_in];
    typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::n_in>(grads_in, gradient);
    relu6_backpass<CONFIG_T>(gradient, input_gradient, pre_activation);
    autograd::array_to_stream<CONFIG_T::n_in>(input_gradient, grads_out);
}

} // namespace nnet

#endif
