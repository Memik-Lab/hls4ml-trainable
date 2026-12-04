#ifndef AUTOGRAD_PERMUTE_BACKPROP_STREAM_H_
#define AUTOGRAD_PERMUTE_BACKPROP_STREAM_H_

// Backward pass of Permute, io_stream: the twin of nnet::permute_backpass (permute_backprop.h) on streams of packets (see
// stream_adapter.h): the whole gradient is read from a stream into a flat array (a permutation needs all of it before the
// first element of the result is known), permuted back by the array kernel and written to a stream. Bit-identical to
// io_parallel.

#include "autograd/permute_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT>
void permute_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::N];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::N];
    autograd::stream_to_array<CONFIG_T::N>(grads_in, gradient);
    permute_backpass<CONFIG_T>(gradient, input_gradient);
    autograd::array_to_stream<CONFIG_T::N>(input_gradient, grads_out);
}

} // namespace nnet

#endif
