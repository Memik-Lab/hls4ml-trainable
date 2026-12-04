#ifndef AUTOGRAD_GAP2D_BACKPROP_STREAM_H_
#define AUTOGRAD_GAP2D_BACKPROP_STREAM_H_

// Backward pass of GlobalAveragePooling2D, io_stream: the twin of nnet::gap2d_backpass (gap2d_backprop.h) on streams of
// packets (see stream_adapter.h): the gradient of the pooled channels is read from a stream, the array kernel spreads it,
// and the gradient of the input is written to a stream. Bit-identical to io_parallel.

#include "autograd/gap2d_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT>
void gap2d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out) {
    const int n_in = CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt;
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_filt];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt];
    autograd::stream_to_array<CONFIG_T::n_filt>(grads_in, gradient);
    gap2d_backpass<CONFIG_T>(gradient, input_gradient);
    autograd::array_to_stream<n_in>(input_gradient, grads_out);
}

} // namespace nnet

#endif
