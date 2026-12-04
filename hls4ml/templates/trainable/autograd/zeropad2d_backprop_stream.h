#ifndef AUTOGRAD_ZEROPAD2D_BACKPROP_STREAM_H_
#define AUTOGRAD_ZEROPAD2D_BACKPROP_STREAM_H_

// Backward pass of ZeroPadding2D, io_stream: the twin of nnet::zeropad2d_backpass (zeropad2d_backprop.h) on streams of
// packets (see stream_adapter.h): the padded gradient is read from a stream into a flat array, cropped by the array kernel
// and written to a stream. Needed for every same-padded convolution of an io_stream project, where upstream inserts a
// ZeroPadding2D node before a valid convolution. Bit-identical to io_parallel.

#include "autograd/stream_adapter.h"
#include "autograd/zeropad2d_backprop.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT>
void zeropad2d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out) {
    const int n_in = CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan;
    const int n_out = CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    zeropad2d_backpass<CONFIG_T>(gradient, input_gradient);
    autograd::array_to_stream<n_in>(input_gradient, grads_out);
}

} // namespace nnet

#endif
