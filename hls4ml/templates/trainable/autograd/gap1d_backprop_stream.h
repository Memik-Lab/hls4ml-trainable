#ifndef AUTOGRAD_GAP1D_BACKPROP_STREAM_H_
#define AUTOGRAD_GAP1D_BACKPROP_STREAM_H_

// Backward pass of GlobalAveragePooling1D, io_stream: the twin of nnet::gap1d_backpass (gap1d_backprop.h) on streams of
// packets (see stream_adapter.h): the gradient of the pooled channels is read from a stream, the array kernel spreads it,
// and the gradient of the input is written to a stream. Bit-identical to io_parallel.

#include "autograd/gap1d_backprop.h"
#include "autograd/gap2d_backprop_stream.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT>
void gap1d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out) {
    gap2d_backpass_stream<gap1d_backprop_detail::as_gap2d<CONFIG_T>>(grads_in, grads_out);
}

} // namespace nnet

#endif
