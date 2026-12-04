#ifndef AUTOGRAD_MAXPOOL1D_BACKPROP_STREAM_H_
#define AUTOGRAD_MAXPOOL1D_BACKPROP_STREAM_H_

// Backward pass of MaxPooling1D, io_stream: the twin of nnet::maxpool1d_backpass (maxpool1d_backprop.h), the MaxPooling2D
// stream twin on a config of height 1: bit-identical to io_parallel.

#include "autograd/maxpool1d_backprop.h"
#include "autograd/maxpool2d_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void maxpool1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                               const DATA_T data_in[CONFIG_T::n_in * CONFIG_T::n_filt]) {
    maxpool2d_backpass_stream<pool1d_detail::as_pool2d<CONFIG_T>>(grads_in, grads_out, data_in);
}

} // namespace nnet

#endif
