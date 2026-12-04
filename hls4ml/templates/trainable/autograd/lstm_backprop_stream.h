#ifndef AUTOGRAD_LSTM_BACKPROP_STREAM_H_
#define AUTOGRAD_LSTM_BACKPROP_STREAM_H_

// Backward pass of a LSTM layer, io_stream: the twin of nnet::lstm_backpass (lstm_backprop.h) on streams of packets (see
// stream_adapter.h): the gradient of the output (the last state, or every step) is read from a stream into a flat array, the
// array kernel does the work, and the gradient of the input sequence is written to a stream, bit-identical to io_parallel.
// The saved input of the forward pass is a flat array. Where the gradient of the layer below is not needed, pass an
// autograd::NullStream.

#include "autograd/lstm_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T, class W_T, class WR_T, class B_T,
          class BR_T>
void lstm_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                          const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[],
                          BR_T br[], bool apply_update, const HYPER_T &hyper) {
    const int n_in = CONFIG_T::n_sequence * CONFIG_T::n_in;
    const int n_out = CONFIG_T::n_sequence_out * CONFIG_T::n_state;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_sequence_out * CONFIG_T::n_state];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_sequence * CONFIG_T::n_in];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    lstm_backpass<CONFIG_T>(gradient, input_gradient, data_in, w, wr, b, br, apply_update, hyper);
    autograd::array_to_stream<n_in>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T, class W_T, class WR_T, class B_T, class BR_T>
void lstm_backpass_stream(hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &,
                          const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[],
                          BR_T br[], bool apply_update, const HYPER_T &hyper) {
    const int n_out = CONFIG_T::n_sequence_out * CONFIG_T::n_state;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_sequence_out * CONFIG_T::n_state];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    lstm_backpass<CONFIG_T>(gradient, (char *)0, data_in, w, wr, b, br, apply_update, hyper);
}

} // namespace nnet

#endif
