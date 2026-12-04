#ifndef AUTOGRAD_ZEROPAD1D_BACKPROP_STREAM_H_
#define AUTOGRAD_ZEROPAD1D_BACKPROP_STREAM_H_

// Backward pass of ZeroPadding1D, io_stream: the twin of nnet::zeropad1d_backpass (zeropad1d_backprop.h) on streams of
// packets (see stream_adapter.h): the ZeroPadding2D twin on the config seen as a config of height 1, bit-identical to
// io_parallel.

#include "autograd/zeropad1d_backprop.h"
#include "autograd/zeropad2d_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT>
void zeropad1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out) {
    zeropad2d_backpass_stream<zeropad1d_backprop_detail::as_zeropad2d<CONFIG_T>>(grads_in, grads_out);
}

} // namespace nnet

#endif
