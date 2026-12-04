#ifndef NNET_MERGE_EXTRA_H_
#define NNET_MERGE_EXTRA_H_

// The forward kernel of Dot on streams, io_stream: hls4ml's Dot layer (flattened inputs, one output) has an array kernel
// (nnet::dot1d in nnet_merge.h) and no stream one, so a project with a Dot layer in io_stream calls a function that does not
// exist. This is the stream twin: the products of the packets summed in the layer's accumulator type and converted once, as
// the array kernel does. CONFIG_T is hls4ml's dot config (n_in, accum_t, product).

#include "hls_stream.h"
#include "nnet_utils/nnet_common.h"
#include "nnet_utils/nnet_merge.h"
#include "nnet_utils/nnet_types.h"

namespace nnet {

template <class input1_T, class input2_T, class res_T, typename CONFIG_T>
void dot1d(hls::stream<input1_T> &data1, hls::stream<input2_T> &data2, hls::stream<res_T> &res) {
    typename CONFIG_T::accum_t acc = 0;
DotLoop:
    for (int i = 0; i < CONFIG_T::n_in / input1_T::size; i++) {
#pragma HLS PIPELINE
        input1_T in_data1 = data1.read();
        input2_T in_data2 = data2.read();
    DotPack:
        for (int j = 0; j < input1_T::size; j++) {
#pragma HLS UNROLL
            acc += CONFIG_T::template product<typename input1_T::value_type, typename input2_T::value_type>::product(
                in_data1[j], in_data2[j]);
        }
    }
    res_T out_data;
    PRAGMA_DATA_PACK(out_data)
    out_data[0] = cast<typename input1_T::value_type, typename res_T::value_type, CONFIG_T>(acc);
    res.write(out_data);
}

} // namespace nnet

#endif
