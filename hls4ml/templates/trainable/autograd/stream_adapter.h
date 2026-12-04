#ifndef AUTOGRAD_STREAM_ADAPTER_H_
#define AUTOGRAD_STREAM_ADAPTER_H_

// What the io_stream backward kernels share: moving a tensor between a stream of packets and a flat array of scalars.
//
// In an io_stream project every tensor is a stream of packets, nnet::array<T, P> with P values each, in the order of the
// flattened tensor (row-major, the same order as the flat arrays of an io_parallel project). The backward kernels of
// io_stream
// ("twins") read the gradient of their output from a stream and write the gradient of their input to a stream; between the
// two they work on flat arrays, with the same code as the io_parallel kernels, so that the two io types are bit-identical by
// construction. N is always the number of scalars of the tensor, a multiple of the packet size.

#include "autograd/types.h"
#include <hls_stream.h>

namespace autograd {

// where the gradient of the layer below is not needed (the layer reads the model input, or nothing upstream is trained)
struct NullStream {};

// read the N scalars of a stream of packets into an array, converting each to T
template <int N, class PKT, class T> void stream_to_array(hls::stream<PKT> &stream, T *array) {
    for (int p = 0; p < N / (int)PKT::size; p++) {
        const PKT packet = stream.read();
        for (int j = 0; j < (int)PKT::size; j++) {
            array[p * PKT::size + j] = T(packet[j]);
        }
    }
}

// write an array of N scalars as packets, converting each to the value type of the packet
template <int N, class T, class PKT> void array_to_stream(const T *array, hls::stream<PKT> &stream) {
    typedef typename PKT::value_type value_t;
    for (int p = 0; p < N / (int)PKT::size; p++) {
        PKT packet;
        for (int j = 0; j < (int)PKT::size; j++) {
            packet[j] = value_t(array[p * PKT::size + j]);
        }
        stream.write(packet);
    }
}

namespace detail {

template <int N, class ACC_T> void add_stream(ACC_T *) {}

template <int N, class ACC_T, class PKT, class... REST>
void add_stream(ACC_T *sum, hls::stream<PKT> &stream, REST &...rest) {
    typedef typename PKT::value_type value_t;
    for (int p = 0; p < N / (int)PKT::size; p++) {
        const PKT packet = stream.read();
        for (int j = 0; j < (int)PKT::size; j++) {
            sum[p * PKT::size + j] += ACC_T(packet[j]);
        }
    }
    add_stream<N>(sum, rest...);
}

} // namespace detail

// the sum of several streams of the same tensor (a layer with several consumers receives one gradient from each), formed in
// ACC_T and written to `out` as packets of its own type
template <int N, class ACC_T, class PKT, class... STREAMS>
void sum_streams(hls::stream<PKT> &out, hls::stream<STREAMS> &...inputs) {
    ACC_T sum[N];
    for (int k = 0; k < N; k++) {
        sum[k] = 0;
    }
    detail::add_stream<N>(sum, inputs...);
    array_to_stream<N>(sum, out);
}

} // namespace autograd

#endif
