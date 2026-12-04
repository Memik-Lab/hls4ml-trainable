#ifndef AUTOGRAD_MERGE_BACKPROP_STREAM_H_
#define AUTOGRAD_MERGE_BACKPROP_STREAM_H_

// Backward pass of Subtract, Average, Multiply, Maximum, Minimum and Dot, io_stream: the twins of the array kernels
// (merge_backprop.h) on streams of packets (see stream_adapter.h): the gradient of the output is read from a stream into a
// flat array, the array kernel forms the gradients of the inputs in the element type of the packets of their streams, and
// each is written to the stream of an input that needs one (an autograd::NullStream for one that does not). The saved inputs
// of the forward pass are flat arrays. Bit-identical to io_parallel.

#include "autograd/merge_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

namespace merge_backprop_stream_detail {

// the gradient of an input: an array of the element type of its stream's packets that the kernel fills and that is then
// written to the stream; for an input that needs none (an autograd::NullStream) the (char *)0 that the kernel skips
template <class STREAM, int N> struct Hold;

template <class PKT, int N> struct Hold<hls::stream<PKT>, N> {
    typedef typename autograd::scalar_of<PKT>::type value_t;
    value_t values[N];
    value_t *array() { return values; }
    void send(hls::stream<PKT> &stream) { autograd::array_to_stream<N>(values, stream); }
};

template <int N> struct Hold<autograd::NullStream, N> {
    char *array() { return (char *)0; }
    void send(autograd::NullStream &) {}
};

} // namespace merge_backprop_stream_detail

template <class CONFIG_T, class GRAD_PKT, class OUT0, class OUT1>
void subtract_backpass_stream(hls::stream<GRAD_PKT> &grads_in, OUT0 &grads_out0, OUT1 &grads_out1) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_elem];
    static merge_backprop_stream_detail::Hold<OUT0, CONFIG_T::n_elem> first;
    static merge_backprop_stream_detail::Hold<OUT1, CONFIG_T::n_elem> second;
    autograd::stream_to_array<CONFIG_T::n_elem>(grads_in, gradient);
    subtract_backpass<CONFIG_T>(gradient, first.array(), second.array());
    first.send(grads_out0);
    second.send(grads_out1);
}

template <class CONFIG_T, class GRAD_PKT, class OUT0, class OUT1>
void average_backpass_stream(hls::stream<GRAD_PKT> &grads_in, OUT0 &grads_out0, OUT1 &grads_out1) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_elem];
    static merge_backprop_stream_detail::Hold<OUT0, CONFIG_T::n_elem> first;
    static merge_backprop_stream_detail::Hold<OUT1, CONFIG_T::n_elem> second;
    autograd::stream_to_array<CONFIG_T::n_elem>(grads_in, gradient);
    average_backpass<CONFIG_T>(gradient, first.array(), second.array());
    first.send(grads_out0);
    second.send(grads_out1);
}

template <class CONFIG_T, class GRAD_PKT, class OUT0, class OUT1, class DATA0, class DATA1>
void multiply_backpass_stream(hls::stream<GRAD_PKT> &grads_in, OUT0 &grads_out0, OUT1 &grads_out1,
                              const DATA0 input0[CONFIG_T::n_elem], const DATA1 input1[CONFIG_T::n_elem]) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_elem];
    static merge_backprop_stream_detail::Hold<OUT0, CONFIG_T::n_elem> first;
    static merge_backprop_stream_detail::Hold<OUT1, CONFIG_T::n_elem> second;
    autograd::stream_to_array<CONFIG_T::n_elem>(grads_in, gradient);
    multiply_backpass<CONFIG_T>(gradient, first.array(), second.array(), input0, input1);
    first.send(grads_out0);
    second.send(grads_out1);
}

template <class CONFIG_T, class GRAD_PKT, class OUT0, class OUT1, class DATA0, class DATA1>
void maximum_backpass_stream(hls::stream<GRAD_PKT> &grads_in, OUT0 &grads_out0, OUT1 &grads_out1,
                             const DATA0 input0[CONFIG_T::n_elem], const DATA1 input1[CONFIG_T::n_elem]) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_elem];
    static merge_backprop_stream_detail::Hold<OUT0, CONFIG_T::n_elem> first;
    static merge_backprop_stream_detail::Hold<OUT1, CONFIG_T::n_elem> second;
    autograd::stream_to_array<CONFIG_T::n_elem>(grads_in, gradient);
    maximum_backpass<CONFIG_T>(gradient, first.array(), second.array(), input0, input1);
    first.send(grads_out0);
    second.send(grads_out1);
}

template <class CONFIG_T, class GRAD_PKT, class OUT0, class OUT1, class DATA0, class DATA1>
void minimum_backpass_stream(hls::stream<GRAD_PKT> &grads_in, OUT0 &grads_out0, OUT1 &grads_out1,
                             const DATA0 input0[CONFIG_T::n_elem], const DATA1 input1[CONFIG_T::n_elem]) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_elem];
    static merge_backprop_stream_detail::Hold<OUT0, CONFIG_T::n_elem> first;
    static merge_backprop_stream_detail::Hold<OUT1, CONFIG_T::n_elem> second;
    autograd::stream_to_array<CONFIG_T::n_elem>(grads_in, gradient);
    minimum_backpass<CONFIG_T>(gradient, first.array(), second.array(), input0, input1);
    first.send(grads_out0);
    second.send(grads_out1);
}

template <class CONFIG_T, class GRAD_PKT, class OUT0, class OUT1, class DATA0, class DATA1>
void dot1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, OUT0 &grads_out0, OUT1 &grads_out1,
                           const DATA0 input0[CONFIG_T::n_in], const DATA1 input1[CONFIG_T::n_in]) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_out];
    static merge_backprop_stream_detail::Hold<OUT0, CONFIG_T::n_in> first;
    static merge_backprop_stream_detail::Hold<OUT1, CONFIG_T::n_in> second;
    autograd::stream_to_array<CONFIG_T::n_out>(grads_in, gradient);
    dot1d_backpass<CONFIG_T>(gradient, first.array(), second.array(), input0, input1);
    first.send(grads_out0);
    second.send(grads_out1);
}

} // namespace nnet

#endif
