#ifndef AUTOGRAD_LAYERNORM_BACKPROP_H_
#define AUTOGRAD_LAYERNORM_BACKPROP_H_

// Backward pass of LayerNormalization (nnet_utils/nnet_layernorm_train.h), io_parallel, and the batch-end update of its
// scale and bias. Per token t over the D features, with xh the normalized input and r = 1 / sqrt(var + epsilon) of the
// forward pass and g = dL/dy * scale:
//
//   dL/dx[i]       = r (g[i] - mean(g) - xh[i] mean(g xh))        (only when needs_input_grad)
//   dscale[i]     += dL/dy[i] xh[i]            (summed over the tokens of the sample and over the batch, in grad_accum_t)
//   dbias[i]      += dL/dy[i]
//
// xh and r are not stored by the forward pass: the kernel runs the forward's own code (layernorm_core) on the saved input,
// so they are bit for bit the values the forward computed, and the forward never has to keep anything. At the last sample of
// a batch (apply_update) the sums are averaged with a rounded shift by batch_log2, cleared and handed to the optimizer as
// the gradients of the "weights" (the scale) and the "bias" (see optimizer.h); the input gradient uses the parameters as
// they are for this sample and the update happens after it.
//
// CONFIG_T is the training config struct of the layer: the forward config (seq_len, n_in = D features, epsilon, scale_t,
// bias_t, accum_t, xhat_t, inv_t) with n_weights, n_bias and n_rows (all D), grad_t, in_grad_t, grad_accum_t, trained,
// needs_input_grad, batch_log2 and rule_t. A frozen layer (trained = false) only passes the gradient through.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"
#include "nnet_utils/nnet_layernorm_train.h"

namespace nnet {

namespace layernorm_backprop_detail {

template <bool B> struct Flag {};

template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t grads_in[CONFIG_T::seq_len * CONFIG_T::n_in],
                    IN_GRAD_T grads_out[CONFIG_T::seq_len * CONFIG_T::n_in],
                    const typename CONFIG_T::xhat_t xh[CONFIG_T::seq_len * CONFIG_T::n_in],
                    const typename CONFIG_T::inv_t r[CONFIG_T::seq_len],
                    const typename CONFIG_T::scale_t scale[CONFIG_T::n_in], Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int features = CONFIG_T::n_in;
    const ap_ufixed<40, 1> inverse_features = 1.0 / (double)features;
    for (int t = 0; t < (int)CONFIG_T::seq_len; t++) {
        acc_t sum_g = 0, sum_gx = 0;
        for (int i = 0; i < features; i++) {
            const int k = t * features + i;
            const acc_t g = acc_t(acc_t(grads_in[k]) * acc_t(scale[i]));
            sum_g += g;
            sum_gx += acc_t(g * acc_t(xh[k]));
        }
        const acc_t mean_g = acc_t(sum_g * inverse_features);
        const acc_t mean_gx = acc_t(sum_gx * inverse_features);
        for (int i = 0; i < features; i++) {
            const int k = t * features + i;
            const acc_t g = acc_t(acc_t(grads_in[k]) * acc_t(scale[i]));
            const acc_t inner = acc_t(acc_t(g - mean_g) - acc_t(acc_t(xh[k]) * mean_gx));
            grads_out[k] = IN_GRAD_T(acc_t(acc_t(r[t]) * inner));
        }
    }
}

// the layer reads the model input, or nothing upstream is trained: no input gradient
template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t[], IN_GRAD_T[], const typename CONFIG_T::xhat_t[],
                    const typename CONFIG_T::inv_t[], const typename CONFIG_T::scale_t[], Flag<false>) {}

} // namespace layernorm_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void layernormalization_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::seq_len * CONFIG_T::n_in],
                                 IN_GRAD_T grads_out[CONFIG_T::seq_len * CONFIG_T::n_in],
                                 const DATA_T data_in[CONFIG_T::seq_len * CONFIG_T::n_in],
                                 typename CONFIG_T::scale_t scale[CONFIG_T::n_in],
                                 typename CONFIG_T::bias_t bias[CONFIG_T::n_in], bool apply_update, const HYPER_T &hyper) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int features = CONFIG_T::n_in;

    // the normalized input and 1/sqrt(var + epsilon) of the forward pass, by the code of the forward pass
    typename CONFIG_T::xhat_t xh[CONFIG_T::seq_len * CONFIG_T::n_in];
    typename CONFIG_T::inv_t r[CONFIG_T::seq_len];
    typename CONFIG_T::xhat_t unused[CONFIG_T::seq_len * CONFIG_T::n_in];
    layernorm_core<DATA_T, typename CONFIG_T::xhat_t, CONFIG_T>(data_in, unused, scale, bias, xh, r);

    layernorm_backprop_detail::input_gradient<CONFIG_T>(grads_in, grads_out, xh, r, scale,
                                                        layernorm_backprop_detail::Flag<CONFIG_T::needs_input_grad>());
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t scale_sum[CONFIG_T::n_in];
    static acc_t bias_sum[CONFIG_T::n_in];
    for (int k = 0; k < (int)(CONFIG_T::seq_len * CONFIG_T::n_in); k++) {
        const int i = k % features;
        scale_sum[i] += acc_t(acc_t(grads_in[k]) * acc_t(xh[k]));
        bias_sum[i] += acc_t(grads_in[k]);
    }

    if (apply_update) {
        static acc_t scale_grad[CONFIG_T::n_in];
        static acc_t bias_grad[CONFIG_T::n_in];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int i = 0; i < features; i++) {
            scale_grad[i] = autograd::rshift_round_sat(scale_sum[i], CONFIG_T::batch_log2);
            scale_sum[i] = 0;
            bias_grad[i] = autograd::rshift_round_sat(bias_sum[i], CONFIG_T::batch_log2);
            bias_sum[i] = 0;
        }
        optimizer.update(scale, bias, scale_grad, bias_grad, hyper);
    }
}

} // namespace nnet

#endif
