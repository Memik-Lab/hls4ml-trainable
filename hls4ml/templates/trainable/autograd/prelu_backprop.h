#ifndef AUTOGRAD_PRELU_BACKPROP_H_
#define AUTOGRAD_PRELU_BACKPROP_H_

// Backward pass of PReLU, io_parallel: y[i] = x[i] for x[i] > 0 and alpha[i] x[i] below (hls4ml's forward kernel: one slope
// per element, trained). For the gradient g = dL/dy of one sample:
//
//   dL/dx[i]    = (x[i] > 0) ? g[i] : alpha[i] g[i]      (only when the layer has to pass the gradient on: needs_input_grad)
//   dalpha[i]  += (x[i] > 0) ? 0 : x[i] g[i]              (summed over the batch, in grad_accum_t)
//
// the test of hls4ml's forward (x > 0; at 0 the product is 0 either way). At the last sample of a batch (apply_update) the
// sums are averaged with a rounded shift by batch_log2, cleared and handed to the optimizer as the gradients of the
// "weights" (the slopes; see optimizer.h): a layer has no bias, so the optimizer is given one dummy element with a zero
// gradient, which stays at zero. As in the other kernels the input gradient uses the slopes as they are for this sample and
// the update happens after it.
//
// CONFIG_T is the training config struct of the layer: the forward config (n_in, param_t) with n_weights (= n_in), n_bias
// and n_rows, grad_t, in_grad_t, grad_accum_t, the flags trained and needs_input_grad, batch_log2 and rule_t. A frozen layer
// (trained = false) only passes the gradient through.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"

namespace nnet {

namespace prelu_backprop_detail {

template <bool B> struct Flag {};

template <class CONFIG_T, class IN_GRAD_T, class DATA_T>
void input_gradient(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in], IN_GRAD_T grads_out[CONFIG_T::n_in],
                    const DATA_T data_in[CONFIG_T::n_in], const typename CONFIG_T::param_t alpha[CONFIG_T::n_in],
                    Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        grads_out[i] = (data_in[i] > 0) ? IN_GRAD_T(grads_in[i]) : IN_GRAD_T(acc_t(acc_t(alpha[i]) * acc_t(grads_in[i])));
    }
}

// the layer reads the model input, or nothing upstream is trained: no input gradient
template <class CONFIG_T, class IN_GRAD_T, class DATA_T>
void input_gradient(const typename CONFIG_T::grad_t[], IN_GRAD_T[], const DATA_T[], const typename CONFIG_T::param_t[],
                    Flag<false>) {}

} // namespace prelu_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void prelu_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in], IN_GRAD_T grads_out[CONFIG_T::n_in],
                    const DATA_T data_in[CONFIG_T::n_in], typename CONFIG_T::param_t alpha[CONFIG_T::n_in],
                    bool apply_update, const HYPER_T &hyper) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::param_t alpha_t;

    prelu_backprop_detail::input_gradient<CONFIG_T>(grads_in, grads_out, data_in, alpha,
                                                    prelu_backprop_detail::Flag<CONFIG_T::needs_input_grad>());
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t alpha_sum[CONFIG_T::n_in];
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        if (!(data_in[i] > 0)) {
            alpha_sum[i] += acc_t(acc_t(data_in[i]) * acc_t(grads_in[i]));
        }
    }

    if (apply_update) {
        static acc_t alpha_grad[CONFIG_T::n_in];
        static acc_t no_bias_grad[1]; // the layer has no bias: its zero gradient leaves the dummy element at zero
        static alpha_t no_bias[1];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
            alpha_grad[i] = autograd::rshift_round_sat(alpha_sum[i], CONFIG_T::batch_log2);
            alpha_sum[i] = 0;
        }
        optimizer.update(alpha, no_bias, alpha_grad, no_bias_grad, hyper);
    }
}

} // namespace nnet

#endif
