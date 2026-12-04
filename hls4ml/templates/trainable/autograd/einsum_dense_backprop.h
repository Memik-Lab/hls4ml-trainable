#ifndef AUTOGRAD_EINSUM_DENSE_BACKPROP_H_
#define AUTOGRAD_EINSUM_DENSE_BACKPROP_H_

// Backward pass of EinsumDense, io_parallel, Latency strategy. hls4ml computes the layer by transposing the input into
// (I, L0, C) (inplace, free data, contracted indices), applying a Dense kernel of C inputs and L1 outputs to each of its (i,
// l0) rows with the weights W_i of the slice i, adding a bias, and transposing the result (out_tpose, I x L0 x L1) into the
// layout of the output (nnet_einsum_dense.h):
//
//   inp_tpose[i][l0][c] = x[transfer_idx<tpose_inp>(...)]       y = transpose<tpose_out>(out_tpose)
//   out_tpose[i][l0][j] = b[i][l0][j] + sum_c W[i][c][j] inp_tpose[i][l0][c]
//
// With the gradient g = dL/dy of one sample, put into the layout of out_tpose (g_tpose[transfer_idx<tpose_out>(r)] = g[r], a
// permutation, so every element arrives once):
//
//   dL/d inp_tpose[i][l0][c] = sum_j W[i][c][j] g_tpose[i][l0][j]      brought back by the permutation of the input
//   dW[i][c][j]            += sum over l0 of inp_tpose[i][l0][c] g_tpose[i][l0][j]       (summed over the batch)
//   db                     += g_tpose, per element, then summed over the elements that share a bias of the Keras layer
//
// The bias hls4ml keeps is the Keras bias broadcast over the output and laid out like out_tpose: one value for each element
// of it. Elements that stand for one parameter of the Keras layer get the sum of their gradients, so that they move together
// (bias_group[e] is the parameter of element e, n_bias_params their number); a layer without a bias (has_bias = false) has a
// zero one that is not trained. At the last sample of a batch (apply_update) the sums are averaged with a rounded shift by
// batch_log2, cleared and handed to the optimizer (optimizer.h). CONFIG_T is the training config struct of the layer:
// hls4ml's config (n_free_data, n_free_kernel, n_contract, n_inplace, tpose_inp_conf, tpose_out_conf, dense_conf, bias_t)
// plus grad_t, in_grad_t, grad_accum_t, the flags trained and needs_input_grad, batch_log2, rule_t, n_weights (I C L1),
// n_bias (I L0 L1) and n_bias_params. Weights are in the layout of the kernel hls4ml makes (I, C, L1).

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"
#include "nnet_utils/nnet_transpose.h"

namespace nnet {

namespace einsum_dense_backprop_detail {

template <bool B> struct Flag {};

template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(
    const typename CONFIG_T::grad_t g_tpose[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace],
    IN_GRAD_T grads_out[CONFIG_T::n_free_data * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    const typename CONFIG_T::dense_conf::weight_t
        weights[CONFIG_T::n_free_kernel * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    constexpr int L0 = CONFIG_T::n_free_data, L1 = CONFIG_T::n_free_kernel, C = CONFIG_T::n_contract,
                  I = CONFIG_T::n_inplace;
    for (int i = 0; i < I; i++) {
        for (int l0 = 0; l0 < L0; l0++) {
            for (int c = 0; c < C; c++) {
                acc_t sum = 0;
                for (int j = 0; j < L1; j++) {
                    sum += acc_t(acc_t(weights[i * C * L1 + c * L1 + j]) * acc_t(g_tpose[(i * L0 + l0) * L1 + j]));
                }
                grads_out[transfer_idx<typename CONFIG_T::tpose_inp_conf>((i * L0 + l0) * C + c)] = IN_GRAD_T(sum);
            }
        }
    }
}

// the layer reads the model input, or nothing upstream is trained: no input gradient
template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t[], IN_GRAD_T[], const typename CONFIG_T::dense_conf::weight_t[],
                    Flag<false>) {}

} // namespace einsum_dense_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void einsum_dense_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace],
    IN_GRAD_T grads_out[CONFIG_T::n_free_data * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    const DATA_T data_in[CONFIG_T::n_free_data * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    typename CONFIG_T::dense_conf::weight_t weights[CONFIG_T::n_free_kernel * CONFIG_T::n_contract * CONFIG_T::n_inplace],
    typename CONFIG_T::bias_t bias[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace],
    const unsigned bias_group[CONFIG_T::n_free_data * CONFIG_T::n_free_kernel * CONFIG_T::n_inplace], bool apply_update,
    const HYPER_T &hyper) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::grad_t grad_t;
    constexpr int L0 = CONFIG_T::n_free_data, L1 = CONFIG_T::n_free_kernel, C = CONFIG_T::n_contract,
                  I = CONFIG_T::n_inplace;
    constexpr int N_OUT = L0 * L1 * I;

    // the gradient in the layout of the Dense kernels' outputs
    static grad_t g_tpose[N_OUT];
    for (int r = 0; r < N_OUT; r++) {
        g_tpose[transfer_idx<typename CONFIG_T::tpose_out_conf>(r)] = grads_in[r];
    }

    einsum_dense_backprop_detail::input_gradient<CONFIG_T>(g_tpose, grads_out, weights,
                                                           einsum_dense_backprop_detail::Flag<CONFIG_T::needs_input_grad>());
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t weight_sum[CONFIG_T::n_weights];
    static acc_t bias_sum[N_OUT];
    for (int i = 0; i < I; i++) {
        for (int l0 = 0; l0 < L0; l0++) {
            for (int c = 0; c < C; c++) {
                const acc_t x = acc_t(data_in[transfer_idx<typename CONFIG_T::tpose_inp_conf>((i * L0 + l0) * C + c)]);
                for (int j = 0; j < L1; j++) {
                    weight_sum[i * C * L1 + c * L1 + j] += acc_t(x * acc_t(g_tpose[(i * L0 + l0) * L1 + j]));
                }
            }
        }
    }
    for (int e = 0; e < N_OUT; e++) {
        bias_sum[e] += acc_t(g_tpose[e]);
    }

    if (apply_update) {
        static acc_t weight_grad[CONFIG_T::n_weights];
        static acc_t bias_grad[N_OUT];
        static acc_t shared[CONFIG_T::n_bias_params];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int k = 0; k < CONFIG_T::n_weights; k++) {
            weight_grad[k] = autograd::rshift_round_sat(weight_sum[k], CONFIG_T::batch_log2);
            weight_sum[k] = 0;
        }
        // the elements of the bias that are one parameter of the Keras layer move together, by the sum of their gradients
        for (int k = 0; k < CONFIG_T::n_bias_params; k++) {
            shared[k] = 0;
        }
        for (int e = 0; e < N_OUT; e++) {
            shared[bias_group[e]] += autograd::rshift_round_sat(bias_sum[e], CONFIG_T::batch_log2);
            bias_sum[e] = 0;
        }
        for (int e = 0; e < N_OUT; e++) {
            // a layer without a bias has a zero one that is not trained
            bias_grad[e] = autograd::has_bias_of<CONFIG_T>::value ? shared[bias_group[e]] : acc_t(0);
        }
        optimizer.update(weights, bias, weight_grad, bias_grad, hyper);
    }
}

} // namespace nnet

#endif
