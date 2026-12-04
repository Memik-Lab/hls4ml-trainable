#ifndef AUTOGRAD_UPSAMPLE_BACKPROP_STREAM_H_
#define AUTOGRAD_UPSAMPLE_BACKPROP_STREAM_H_

// Backward pass of UpSampling1D and UpSampling2D, io_stream: the twin of nnet::upsample_backpass (upsample_backprop.h) on
// streams of packets (see stream_adapter.h): the gradient of the output is read from a stream, the array kernel sums the
// blocks, and the gradient of the input is written to a stream. Bit-identical to io_parallel.

#include "autograd/stream_adapter.h"
#include "autograd/upsample_backprop.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT>
void upsample_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out) {
    const int n_in = CONFIG_T::height * CONFIG_T::width * CONFIG_T::n_chan;
    const int n_out = CONFIG_T::new_height * CONFIG_T::new_width * CONFIG_T::n_chan;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::new_height * CONFIG_T::new_width * CONFIG_T::n_chan];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::height * CONFIG_T::width * CONFIG_T::n_chan];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    upsample_backpass<CONFIG_T>(gradient, input_gradient);
    autograd::array_to_stream<n_in>(input_gradient, grads_out);
}

} // namespace nnet

#endif
