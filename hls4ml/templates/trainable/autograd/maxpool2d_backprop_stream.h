#ifndef AUTOGRAD_MAXPOOL2D_BACKPROP_STREAM_H_
#define AUTOGRAD_MAXPOOL2D_BACKPROP_STREAM_H_

// Backward pass of MaxPooling2D, io_stream: the twin of nnet::maxpool2d_backpass (maxpool2d_backprop.h) on streams of
// packets (see stream_adapter.h). The gradient of the output is read from a stream into a flat array, the array kernel finds
// the maxima again in the saved input (a flat array) and the gradient of the input is written to a stream: bit-identical to
// io_parallel.

#include "autograd/maxpool2d_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T>
void maxpool2d_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                               const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt]) {
    const int n_in = CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt;
    const int n_out = CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt;
    static typename CONFIG_T::grad_t gradient[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt];
    static typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt];
    autograd::stream_to_array<n_out>(grads_in, gradient);
    maxpool2d_backpass<CONFIG_T>(gradient, input_gradient, data_in);
    autograd::array_to_stream<n_in>(input_gradient, grads_out);
}

} // namespace nnet

#endif
