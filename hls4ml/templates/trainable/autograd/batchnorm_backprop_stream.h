#ifndef AUTOGRAD_BATCHNORM_BACKPROP_STREAM_H_
#define AUTOGRAD_BATCHNORM_BACKPROP_STREAM_H_

// Backward pass of BatchNormalization, io_stream: the twin of nnet::batchnorm_backpass (batchnorm_backprop.h) that reads the
// gradient of the output from a stream of packets and writes the gradient of the input to one (see stream_adapter.h). The
// saved input of the forward pass is a flat array (the writer reads the cloned stream into it). The work is the array
// kernel's, so the two io types agree bit for bit. Where the gradient of the layer below is not needed, pass an
// autograd::NullStream.

#include "autograd/batchnorm_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class IN_PKT, class DATA_T, class HYPER_T>
void batchnorm_backpass_stream(hls::stream<GRAD_PKT> &grads_in, hls::stream<IN_PKT> &grads_out,
                               const DATA_T data_in[CONFIG_T::n_in],
                               typename CONFIG_T::scale_t scale[CONFIG_T::n_scale_bias],
                               typename CONFIG_T::bias_t bias[CONFIG_T::n_scale_bias], bool apply_update,
                               const HYPER_T &hyper) {
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_in];
    typename CONFIG_T::in_grad_t input_gradient[CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::n_in>(grads_in, gradient);
    batchnorm_backpass<CONFIG_T>(gradient, input_gradient, data_in, scale, bias, apply_update, hyper);
    autograd::array_to_stream<CONFIG_T::n_in>(input_gradient, grads_out);
}

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T>
void batchnorm_backpass_stream(hls::stream<GRAD_PKT> &grads_in, autograd::NullStream &, const DATA_T data_in[CONFIG_T::n_in],
                               typename CONFIG_T::scale_t scale[CONFIG_T::n_scale_bias],
                               typename CONFIG_T::bias_t bias[CONFIG_T::n_scale_bias], bool apply_update,
                               const HYPER_T &hyper) {
    typename CONFIG_T::grad_t gradient[CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::n_in>(grads_in, gradient);
    batchnorm_backpass<CONFIG_T>(gradient, (char *)0, data_in, scale, bias, apply_update, hyper);
}

} // namespace nnet

#endif
