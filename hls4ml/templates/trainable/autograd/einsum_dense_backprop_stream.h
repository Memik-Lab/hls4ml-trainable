#ifndef AUTOGRAD_EINSUM_DENSE_BACKPROP_STREAM_H_
#define AUTOGRAD_EINSUM_DENSE_BACKPROP_STREAM_H_

// Backward pass of EinsumDense, io_stream: the twin of nnet::einsum_dense_backpass (einsum_dense_backprop.h) that reads the
// gradient of the output from a stream of packets and writes the gradient of the input to one (see stream_adapter.h). The
// saved input of the forward pass is a flat array (the writer reads the cloned stream into it). The work is the array
// kernel's, so the two io types agree bit for bit. Where the gradient of the layer below is not needed, pass an
// autograd::NullStream.

#include "autograd/einsum_dense_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T>
void einsum_dense_backpass_stream(
    hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
    const DATA_T data_in[CONFIG_T::n_free_data * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    typename CONFIG_T::dense_conf::weight_t weights[CONFIG_T::n_free_kernel * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    typename CONFIG_T::bias_t bias[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace],
    const unsigned bias_group[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace], bool apply_update,
    const HYPER_T &hyper) {
    const int n_in = CONFIG_T::n_free_data * CONFIG_T::n_contract * CONFIG_T::n_inplace;
    const int n_out = CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_free_data * CONFIG_T::n_contract * CONFIG_T::n_inplace];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    einsum_dense_backpass<CONFIG_T>(gradient, input_gradient, data_in, weights, bias, bias_group, apply_update, hyper);
    autograd::array_to_stream<n_in>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T>
void einsum_dense_backpass_stream(
    hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &,
    const DATA_T data_in[CONFIG_T::n_free_data * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    typename CONFIG_T::dense_conf::weight_t weights[CONFIG_T::n_free_kernel * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    typename CONFIG_T::bias_t bias[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace],
    const unsigned bias_group[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace], bool apply_update,
    const HYPER_T &hyper) {
    const int n_out = CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    einsum_dense_backpass<CONFIG_T>(gradient, (char *)0, data_in, weights, bias, bias_group, apply_update, hyper);
}

} // namespace nnet

#endif
