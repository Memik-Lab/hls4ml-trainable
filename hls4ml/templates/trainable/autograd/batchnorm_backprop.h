#ifndef AUTOGRAD_BATCHNORM_BACKPROP_H_
#define AUTOGRAD_BATCHNORM_BACKPROP_H_

// Backward pass of BatchNormalization in inference mode, io_parallel. hls4ml folds the statistics into a per-channel scale
// and bias (y = scale[c] x + bias[c], the channel c of element k being k % n_scale_bias: channels last; a normalization
// after a Dense layer has one channel per element) and these two are the parameters that are trained; the moving mean and
// variance are constants of the model. For the gradient g = dL/dy of one sample:
//
//   dL/dx[k]   = scale[c] g[k]               (only when the layer has to pass the gradient on: needs_input_grad)
//   dscale[c] += x[k] g[k]                   (summed over the batch and over the elements of the channel, in grad_accum_t)
//   dbias[c]  += g[k]
//
// At the last sample of a batch (apply_update) the sums are averaged with a rounded shift by batch_log2, cleared and handed
// to the optimizer as the gradients of the "weights" (the scale) and the "bias" (see optimizer.h); a config with
// train_scale = false (ApplyAlpha) hands over a zero gradient for the scale, one with has_bias = false a zero gradient for the
// bias. Like the other kernels,
// the input gradient uses the parameters as they are for this sample and the update happens after it.
//
// CONFIG_T is the training config struct of the layer: the forward config (n_in, n_filt, n_scale_bias, scale_t, bias_t) with
// n_weights, n_bias and n_rows (all n_scale_bias, for the update rules), grad_t, in_grad_t, grad_accum_t, the flags trained
// and needs_input_grad, batch_log2 and rule_t. A frozen layer (trained = false) only passes the gradient through.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"

namespace nnet {

namespace batchnorm_backprop_detail {

template <bool B> struct Flag {};

template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in], IN_GRAD_T grads_out[CONFIG_T::n_in],
                    const typename CONFIG_T::scale_t scale[CONFIG_T::n_scale_bias], Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    for (int k = 0; k < (int)CONFIG_T::n_in; k++) {
        grads_out[k] = IN_GRAD_T(acc_t(acc_t(scale[k % CONFIG_T::n_scale_bias]) * acc_t(grads_in[k])));
    }
}

// the layer reads the model input, or nothing upstream is trained: no input gradient
template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t[], IN_GRAD_T[], const typename CONFIG_T::scale_t[], Flag<false>) {}

} // namespace batchnorm_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void batchnorm_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in], IN_GRAD_T grads_out[CONFIG_T::n_in],
                        const DATA_T data_in[CONFIG_T::n_in], typename CONFIG_T::scale_t scale[CONFIG_T::n_scale_bias],
                        typename CONFIG_T::bias_t bias[CONFIG_T::n_scale_bias], bool apply_update, const HYPER_T &hyper) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int n = CONFIG_T::n_scale_bias;

    batchnorm_backprop_detail::input_gradient<CONFIG_T>(grads_in, grads_out, scale,
                                                        batchnorm_backprop_detail::Flag<CONFIG_T::needs_input_grad>());
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t scale_sum[CONFIG_T::n_scale_bias];
    static acc_t bias_sum[CONFIG_T::n_scale_bias];
    for (int k = 0; k < (int)CONFIG_T::n_in; k++) {
        const int c = k % CONFIG_T::n_scale_bias;
        scale_sum[c] += acc_t(acc_t(data_in[k]) * acc_t(grads_in[k]));
        bias_sum[c] += acc_t(grads_in[k]);
    }

    if (apply_update) {
        static acc_t scale_grad[CONFIG_T::n_scale_bias];
        static acc_t bias_grad[CONFIG_T::n_scale_bias];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int c = 0; c < n; c++) {
            // the scale of an ApplyAlpha layer is not trained, nor is a bias that the Keras layer does not have
            scale_grad[c] = autograd::train_scale_of<CONFIG_T>::value
                                ? autograd::rshift_round_sat(scale_sum[c], CONFIG_T::batch_log2)
                                : acc_t(0);
            scale_sum[c] = 0;
            bias_grad[c] = autograd::has_bias_of<CONFIG_T>::value
                               ? autograd::rshift_round_sat(bias_sum[c], CONFIG_T::batch_log2)
                               : acc_t(0);
            bias_sum[c] = 0;
        }
        optimizer.update(scale, bias, scale_grad, bias_grad, hyper);
    }
}

} // namespace nnet

#endif
