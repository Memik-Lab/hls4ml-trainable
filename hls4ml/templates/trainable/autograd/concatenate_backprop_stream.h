#ifndef AUTOGRAD_CONCATENATE_BACKPROP_STREAM_H_
#define AUTOGRAD_CONCATENATE_BACKPROP_STREAM_H_

// Backward pass of Concatenate, io_stream: the twin of nnet::concatenate_backpass (concatenate_backprop.h) on streams of
// packets (see stream_adapter.h): the gradient of the output is read from a stream into a flat array, the array kernel cuts
// it into the gradients of the inputs in the element type of the packets of their streams, and each is written to the stream
// of an input that needs one (an autograd::NullStream for one that does not), in the packets of that stream. Bit-identical
// to io_parallel.

#include "autograd/concatenate_backprop.h"
#include "autograd/merge_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class OUT0, class OUT1>
void concatenate_backpass_stream(hls::stream<GRAD_PKT> &grads_in, OUT0 &grads_out0, OUT1 &grads_out1) {
    const int n_a = CONFIG_T::cat_outer * CONFIG_T::cat_a * CONFIG_T::cat_inner;
    const int n_b = CONFIG_T::cat_outer * CONFIG_T::cat_b * CONFIG_T::cat_inner;
    const int n_out = n_a + n_b;
    static
        typename CONFIG_T::grad_t gradient[CONFIG_T::cat_outer * (CONFIG_T::cat_a + CONFIG_T::cat_b) * CONFIG_T::cat_inner];
    static merge_backprop_stream_detail::Hold<OUT0, n_a> first;
    static merge_backprop_stream_detail::Hold<OUT1, n_b> second;
    autograd::stream_to_array<n_out>(grads_in, gradient);
    concatenate_backpass<CONFIG_T>(gradient, first.array(), second.array());
    first.send(grads_out0);
    second.send(grads_out1);
}

} // namespace nnet

#endif
