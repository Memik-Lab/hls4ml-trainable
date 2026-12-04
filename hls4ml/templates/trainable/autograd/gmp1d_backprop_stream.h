#ifndef AUTOGRAD_GMP1D_BACKPROP_STREAM_H_
#define AUTOGRAD_GMP1D_BACKPROP_STREAM_H_

// Backward pass of GlobalMaxPooling1D, io_stream: the twin of nnet::gmp1d_backpass (gmp1d_backprop.h), the
// GlobalMaxPooling2D stream twin on a config of height 1: bit-identical to io_parallel.

#include "autograd/gmp1d_backprop.h"
#include "autograd/gmp2d_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void gmp1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                           const DATA_T data_in[CONFIG_T::n_in * CONFIG_T::n_filt]) {
    gmp2d_backpass_stream<pool1d_detail::as_global_pool2d<CONFIG_T>>(grads_in, grads_out, data_in);
}

} // namespace nnet

#endif
