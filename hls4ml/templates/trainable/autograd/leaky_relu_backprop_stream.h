#ifndef AUTOGRAD_LEAKY_RELU_BACKPROP_STREAM_H_
#define AUTOGRAD_LEAKY_RELU_BACKPROP_STREAM_H_

// Backward pass of LeakyReLU, io_stream: the twin of nnet::leaky_relu_backpass (leaky_relu_backprop.h) on streams of packets
// (see stream_adapter.h), bit-identical to the io_parallel kernel because the array kernel does the work.

#include "autograd/leaky_relu_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void leaky_relu_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                                const DATA_T pre_activation[CONFIG_T::n_in]) {
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_in];
    typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::n_in>(grads_in, gradient);
    leaky_relu_backpass<CONFIG_T>(gradient, input_gradient, pre_activation);
    autograd::array_to_stream<CONFIG_T::n_in>(input_gradient, grads_out);
}

} // namespace nnet

#endif
