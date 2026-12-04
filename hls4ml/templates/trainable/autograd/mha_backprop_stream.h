#ifndef AUTOGRAD_MHA_BACKPROP_STREAM_H_
#define AUTOGRAD_MHA_BACKPROP_STREAM_H_

// Backward pass of multi-head self-attention, io_stream: the twin of nnet::multiheadattention_backpass (mha_backprop.h) on
// streams of packets (see stream_adapter.h): the gradient of the output is read from a stream into a flat (tokens, features)
// array, the array kernel does the work, and the gradient of the input is written to a stream, so the result is
// bit-identical to io_parallel's. The saved input of the forward pass is a flat array. Where the gradient of the layer below
// is not needed, pass an autograd::NullStream.

#include "autograd/mha_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T, class WQ, class BQ, class WK, class BK,
          class WV, class BV, class WO, class BO>
void multiheadattention_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                                        const DATA_T data_in[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                                        WQ wq[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                        BQ bq[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                        WK wk[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                        BK bk[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                        WV wv[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                                        BV bv[CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                                        WO wo[CONFIG_T::num_heads * CONFIG_T::head_dim_value * CONFIG_T::feature_dim],
                                        BO bo[CONFIG_T::feature_dim], bool apply_update, const HYPER_T &hyper) {
    const int n = CONFIG_T::seq_len * CONFIG_T::feature_dim;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::seq_len * CONFIG_T::feature_dim];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::seq_len * CONFIG_T::feature_dim];
    autograd::stream_to_array<n>(grads_in, gradient);
    multiheadattention_backpass<CONFIG_T>(gradient, input_gradient, data_in, wq, bq, wk, bk, wv, bv, wo, bo, apply_update,
                                          hyper);
    autograd::array_to_stream<n>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T, class WQ, class BQ, class WK, class BK, class WV,
          class BV, class WO, class BO>
void multiheadattention_backpass_stream(hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &,
                                        const DATA_T data_in[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                                        WQ wq[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                        BQ bq[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                        WK wk[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                        BK bk[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                        WV wv[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                                        BV bv[CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                                        WO wo[CONFIG_T::num_heads * CONFIG_T::head_dim_value * CONFIG_T::feature_dim],
                                        BO bo[CONFIG_T::feature_dim], bool apply_update, const HYPER_T &hyper) {
    const int n = CONFIG_T::seq_len * CONFIG_T::feature_dim;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::seq_len * CONFIG_T::feature_dim];
    autograd::stream_to_array<n>(grads_in, gradient);
    multiheadattention_backpass<CONFIG_T>(gradient, (char *)0, data_in, wq, bq, wk, bk, wv, bv, wo, bo, apply_update, hyper);
}

} // namespace nnet

#endif
