#ifndef AUTOGRAD_CROPPING1D_BACKPROP_STREAM_H_
#define AUTOGRAD_CROPPING1D_BACKPROP_STREAM_H_

// Backward pass of Cropping1D, io_stream: the twin of nnet::cropping1d_backpass (cropping1d_backprop.h), the Cropping2D
// stream twin on a config of height 1: bit-identical to io_parallel.

#include "autograd/cropping1d_backprop.h"
#include "autograd/cropping2d_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT>
void cropping1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out) {
    cropping2d_backpass_stream<cropping1d_backprop_detail::as_cropping2d<CONFIG_T>>(grads_in, grads_out);
}

} // namespace nnet

#endif
