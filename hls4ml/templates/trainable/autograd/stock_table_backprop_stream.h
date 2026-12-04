#ifndef AUTOGRAD_STOCK_TABLE_BACKPROP_STREAM_H_
#define AUTOGRAD_STOCK_TABLE_BACKPROP_STREAM_H_

// Backward pass of softplus and softsign, io_stream: the twins of nnet::softplus_backpass and nnet::softsign_backpass
// (stock_table_backprop.h) on streams of packets (see stream_adapter.h); the input saved from the forward pass is a flat
// array. Bit-identical to the io_parallel kernels because the array kernels do the work.

#include "autograd/stock_table_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void softplus_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                              const DATA_T pre_activation[CONFIG_T::n_in]) {
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_in];
    typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::n_in>(grads_in, gradient);
    softplus_backpass<CONFIG_T>(gradient, input_gradient, pre_activation);
    autograd::array_to_stream<CONFIG_T::n_in>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void softsign_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                              const DATA_T pre_activation[CONFIG_T::n_in]) {
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_in];
    typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::n_in>(grads_in, gradient);
    softsign_backpass<CONFIG_T>(gradient, input_gradient, pre_activation);
    autograd::array_to_stream<CONFIG_T::n_in>(input_gradient, grads_out);
}

} // namespace nnet

#endif
