#ifndef NNET_EINSUM_DENSE_STREAM_H_
#define NNET_EINSUM_DENSE_STREAM_H_

// The forward kernel of EinsumDense on streams, io_stream: hls4ml's layer has an array kernel (nnet::einsum_dense in
// nnet_einsum_dense.h) and refuses io_stream. The layer needs all its input before it can write any output (it transposes
// both), so this twin reads the packets of the input into an array, runs the array kernel and writes the packets of the
// result: the arithmetic is the array kernel's.

#include "hls_stream.h"
#include "nnet_utils/nnet_einsum_dense.h"
#include "nnet_utils/nnet_types.h"

namespace nnet {

template <class data_T, class res_T, typename CONFIG_T>
void einsum_dense(
    hls::stream<data_T> &data, hls::stream<res_T> &res,
    typename CONFIG_T::dense_conf::weight_t weights[CONFIG_T::n_free_kernel * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    typename CONFIG_T::dense_conf::bias_t biases[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace]) {
    constexpr unsigned n_in = CONFIG_T::n_free_data * CONFIG_T::n_contract * CONFIG_T::n_inplace;
    constexpr unsigned n_out = CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace;
    typename data_T::value_type in_buffer[n_in];
    typename res_T::value_type out_buffer[n_out];

EinsumDenseRead:
    for (unsigned i = 0; i < n_in / data_T::size; i++) {
#pragma HLS PIPELINE
        data_T in_data = data.read();
        for (unsigned j = 0; j < data_T::size; j++) {
#pragma HLS UNROLL
            in_buffer[i * data_T::size + j] = in_data[j];
        }
    }

    einsum_dense<typename data_T::value_type, typename res_T::value_type, CONFIG_T>(in_buffer, out_buffer, weights, biases);

EinsumDenseWrite:
    for (unsigned i = 0; i < n_out / res_T::size; i++) {
#pragma HLS PIPELINE
        res_T out_data;
        PRAGMA_DATA_PACK(out_data)
        for (unsigned j = 0; j < res_T::size; j++) {
#pragma HLS UNROLL
            out_data[j] = out_buffer[i * res_T::size + j];
        }
        res.write(out_data);
    }
}

} // namespace nnet

#endif
