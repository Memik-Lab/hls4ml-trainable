#ifndef AUTOGRAD_AVGPOOL1D_BACKPROP_STREAM_H_
#define AUTOGRAD_AVGPOOL1D_BACKPROP_STREAM_H_

// Backward pass of AveragePooling1D, io_stream: the twin of nnet::avgpool1d_backpass (avgpool1d_backprop.h), the
// AveragePooling2D stream twin on a config of height 1: bit-identical to io_parallel.

#include "autograd/avgpool1d_backprop.h"
#include "autograd/avgpool2d_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT>
void avgpool1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out) {
    avgpool2d_backpass_stream<pool1d_detail::as_pool2d<CONFIG_T>>(grads_in, grads_out);
}

} // namespace nnet

#endif
