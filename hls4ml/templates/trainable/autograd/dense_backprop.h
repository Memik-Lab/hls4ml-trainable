#ifndef AUTOGRAD_DENSE_BACKPROP_H_
#define AUTOGRAD_DENSE_BACKPROP_H_

// Backward pass of a Dense layer, io_parallel. For y = x W + b and the gradient g = dL/dy of one sample:
//
//   dL/dx[i]   = sum_j W[i][j] g[j]          (only when the layer has to pass the gradient on: needs_input_grad)
//   dW[i][j]  += x[i] g[j]                   (summed over the batch, in grad_accum_t)
//   db[j]     += g[j]
//
// At the last sample of a batch (apply_update) the sums are averaged with a rounded shift by batch_log2, cleared, and handed
// to the optimizer, which updates the weights and the bias in place (see optimizer.h). dL/dx is computed from the weights as
// they are for this sample: the update happens after it, so all samples of a batch see the same weights.
//
// CONFIG_T is the training config struct of the layer (writer: trainable_parameters.h): the forward config (n_in, n_out,
// weight_t, bias_t) with grad_t (the type of g), in_grad_t (the type of dL/dx), grad_accum_t, the flags trained and
// needs_input_grad, batch_log2 and rule_t (the update rule, e.g. autograd::Sgd). A weight lives at mat_index(i, j), in the
// layer's own storage order (see types.h); the accumulators and the averaged gradients use the same order.
// The sums and products are formed in grad_accum_t; every conversion into a narrower type uses that type's own rounding
// and saturation. A frozen layer (trained = false) only passes the gradient through.
//
// Weights in one memory (serial_weights, the Resource strategy): the input gradient takes one weight a cycle. The terms and
// their order are those of the loops of the Latency strategy, so the values are the same.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"

namespace nnet {

namespace dense_backprop_detail {

template <bool B> struct Flag {};

// the terms of dL/dx, one input after another
template <class CONFIG_T, class IN_GRAD_T>
void input_terms(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_out], IN_GRAD_T grads_out[CONFIG_T::n_in],
                 const typename CONFIG_T::weight_t weights[CONFIG_T::n_in * CONFIG_T::n_out], Flag<false>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        acc_t acc = 0;
        for (int j = 0; j < (int)CONFIG_T::n_out; j++) {
            const int k = autograd::mat_index<CONFIG_T, CONFIG_T::n_in, CONFIG_T::n_out>(i, j);
            acc += acc_t(acc_t(autograd::WeightValue<typename CONFIG_T::weight_t>::of(weights[k])) * acc_t(grads_in[j]));
        }
        grads_out[i] = IN_GRAD_T(acc);
    }
}

// the same terms, one a cycle, for weights in one memory (serial_weights): one loop over inputs and outputs, so that no
// cycle is lost between two inputs
template <class CONFIG_T, class IN_GRAD_T>
void input_terms(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_out], IN_GRAD_T grads_out[CONFIG_T::n_in],
                 const typename CONFIG_T::weight_t weights[CONFIG_T::n_in * CONFIG_T::n_out], Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    acc_t acc = 0;
    int i = 0, j = 0;
    for (int s = 0; s < (int)(CONFIG_T::n_in * CONFIG_T::n_out); s++) {
#pragma HLS PIPELINE II = 1
        if (j == 0) {
            acc = 0;
        }
        const int k = autograd::mat_index<CONFIG_T, CONFIG_T::n_in, CONFIG_T::n_out>(i, j);
        acc += acc_t(acc_t(autograd::WeightValue<typename CONFIG_T::weight_t>::of(weights[k])) * acc_t(grads_in[j]));
        if (j == (int)CONFIG_T::n_out - 1) {
            grads_out[i] = IN_GRAD_T(acc);
            j = 0;
            i++;
        } else {
            j++;
        }
    }
}

template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_out], IN_GRAD_T grads_out[CONFIG_T::n_in],
                    const typename CONFIG_T::weight_t weights[CONFIG_T::n_in * CONFIG_T::n_out], Flag<true>) {
    input_terms<CONFIG_T>(grads_in, grads_out, weights, Flag<autograd::serial_weights_of<CONFIG_T>::value>());
}

// the layer reads the model input, or nothing upstream is trained: no input gradient
template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t[], IN_GRAD_T[], const typename CONFIG_T::weight_t[], Flag<false>) {}

} // namespace dense_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void dense_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_out], IN_GRAD_T grads_out[CONFIG_T::n_in],
                    const DATA_T data_in[CONFIG_T::n_in],
                    typename CONFIG_T::weight_t weights[CONFIG_T::n_in * CONFIG_T::n_out],
                    typename CONFIG_T::bias_t biases[CONFIG_T::n_out], bool apply_update, const HYPER_T &hyper) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int n_weights = CONFIG_T::n_in * CONFIG_T::n_out;

    dense_backprop_detail::input_gradient<CONFIG_T>(grads_in, grads_out, weights,
                                                    dense_backprop_detail::Flag<CONFIG_T::needs_input_grad>());
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t weight_sum[CONFIG_T::n_in * CONFIG_T::n_out];
    static acc_t bias_sum[CONFIG_T::n_out];
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        for (int j = 0; j < (int)CONFIG_T::n_out; j++) {
            const int k = autograd::mat_index<CONFIG_T, CONFIG_T::n_in, CONFIG_T::n_out>(i, j);
            weight_sum[k] += acc_t(acc_t(data_in[i]) * acc_t(grads_in[j]));
        }
    }
    if (autograd::has_bias_of<CONFIG_T>::value) {
        for (int j = 0; j < (int)CONFIG_T::n_out; j++) {
            bias_sum[j] += acc_t(grads_in[j]);
        }
    }

    if (apply_update) {
        static acc_t weight_grad[CONFIG_T::n_in * CONFIG_T::n_out];
        static acc_t bias_grad[CONFIG_T::n_out];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int k = 0; k < n_weights; k++) {
            weight_grad[k] = autograd::rshift_round_sat(weight_sum[k], CONFIG_T::batch_log2);
            weight_sum[k] = 0;
        }
        for (int j = 0; j < (int)CONFIG_T::n_out; j++) {
            bias_grad[j] = autograd::rshift_round_sat(bias_sum[j], CONFIG_T::batch_log2);
            bias_sum[j] = 0;
        }
        optimizer.update(weights, biases, weight_grad, bias_grad, hyper);
    }
}

} // namespace nnet

#endif
