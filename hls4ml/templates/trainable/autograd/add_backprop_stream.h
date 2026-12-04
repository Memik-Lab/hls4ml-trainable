#ifndef AUTOGRAD_ADD_BACKPROP_STREAM_H_
#define AUTOGRAD_ADD_BACKPROP_STREAM_H_

// Backward pass of Add (two inputs), io_stream: the twin of nnet::add_backpass (add_backprop.h) on streams of packets (see
// stream_adapter.h): the gradient of the sum is read from a stream once and written to the stream of each input that needs
// one (an autograd::NullStream for one that does not), in the packets of that stream. A tensor that feeds two layers goes
// through upstream's Clone layer in io_stream; the walk treats the Clone as a pass-through and sums the two gradients
// (autograd::sum_streams). Bit-identical to io_parallel.

#include "autograd/add_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

namespace add_backprop_stream_detail {

template <int N, class T, class PKT> void emit(hls::stream<PKT> &stream, const T *gradient) {
    autograd::array_to_stream<N>(gradient, stream);
}

template <int N, class T> void emit(autograd::NullStream &, const T *) {}

} // namespace add_backprop_stream_detail

template <class CONFIG_T, class GRAD_PKT, class OUT0, class OUT1>
void add_backpass_stream(hls::stream<GRAD_PKT> &grads_in, OUT0 &grads_out0, OUT1 &grads_out1) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_elem];
    autograd::stream_to_array<CONFIG_T::n_elem>(grads_in, gradient);
    add_backprop_stream_detail::emit<CONFIG_T::n_elem>(grads_out0, gradient);
    add_backprop_stream_detail::emit<CONFIG_T::n_elem>(grads_out1, gradient);
}

} // namespace nnet

#endif
