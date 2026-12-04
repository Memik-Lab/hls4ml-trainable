#ifndef AUTOGRAD_SIMPLE_RNN_BACKPROP_H_
#define AUTOGRAD_SIMPLE_RNN_BACKPROP_H_

// Backward pass of a SimpleRNN layer (back-propagation through time), io_parallel, and the batch-end update of its parameter
// arrays. Called once per sample with the gradient of the output: dL/dh_T of the last state (n_sequence_out = 1) or dL/dh_t
// of every step (return_sequences, n_sequence_out = n_sequence), injected at each reverse step. With h_0 = 0:
//
//   h_t = act(W x_t + b + U h_{t-1} + br)          act = tanh, sigmoid, relu or linear (what hls4ml's cell offers)
//
// The forward of the sample is run again from the saved input, step by step, with the pieces of upstream's own cell
// (nnet::simple_rnn_static in nnet_recurrent.h): the two dense products with the layer's own mult configs, the layer's
// activation functor, the same cast of the state to the layer's result type, so that the recorded sums and states are bit
// for bit those of the forward pass (simple_rnn_forward_record is what the tests compare with nnet::simple_rnn_stack). Then,
// from t = T - 1 down, with the derivative of the activation (tanh: 1 - h^2 and sigmoid: h (1 - h), from the recorded state,
// as the activation kernels do; relu: 1 where the recorded sum is positive; linear: 1; CONFIG_T::rnn_activation says which):
//
//   a  = dh act'(h_t)
//   dW += x (x) a,   db += a,   dU += h_{t-1} (x) a,   dx = W a,   dh_{t-1} = U a
//
// Keras' SimpleRNN has no recurrent bias: hls4ml's br is zeros that the update leaves alone (a zero gradient is handed to
// the optimizer). CONFIG_T is the training config struct of the layer: upstream's recurrent config (n_in, n_state,
// n_sequence, n_sequence_out, mult_config1, mult_config2, ACT_CONFIG_T, activation and the types accum_t, weight_t, ...)
// with state_t (the layer's result type, in which the state is held), grad_t, in_grad_t, grad_accum_t, opt_m_t, opt_v_t,
// rule_t, trained, needs_input_grad and batch_log2. Weights are in Keras' order (the latency strategy; the Resource strategy
// has another forward cell and is refused).

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"
#include "nnet_utils/nnet_dense.h"
#include "nnet_utils/nnet_recurrent.h"

namespace nnet {

namespace simple_rnn_backprop_detail {

template <class CONFIG_T, int N_WEIGHTS, int N_BIAS> struct sized : CONFIG_T {
    static const int n_weights = N_WEIGHTS;
    static const int n_bias = N_BIAS;
    static const int n_rows = N_BIAS;
};

template <int BATCH_LOG2, class ACC_T> void average(ACC_T *sum, ACC_T *grad, int n) {
    for (int k = 0; k < n; k++) {
        grad[k] = autograd::rshift_round_sat(sum[k], BATCH_LOG2);
        sum[k] = 0;
    }
}

// the derivative of the activation at a step, from its recorded sum s and state h; ACT is the member rnn_activation of the
// config: 0 tanh, 1 sigmoid, 2 relu, 3 linear
template <int ACT, class ACC_T> struct derivative;
template <class ACC_T> struct derivative<0, ACC_T> {
    static ACC_T of(const ACC_T &, const ACC_T &h) { return ACC_T(ACC_T(1) - ACC_T(h * h)); }
};
template <class ACC_T> struct derivative<1, ACC_T> {
    static ACC_T of(const ACC_T &, const ACC_T &h) { return ACC_T(h * ACC_T(ACC_T(1) - h)); }
};
template <class ACC_T> struct derivative<2, ACC_T> {
    static ACC_T of(const ACC_T &s, const ACC_T &) { return s > 0 ? ACC_T(1) : ACC_T(0); }
};
template <class ACC_T> struct derivative<3, ACC_T> {
    static ACC_T of(const ACC_T &, const ACC_T &) { return ACC_T(1); }
};

} // namespace simple_rnn_backprop_detail

// the forward of a sample, recording per step the sum before the activation and the state (h_seq[t] is h_{t-1}, h_seq[0] =
// 0)
template <class CONFIG_T, class DATA_T, class W_T, class WR_T, class B_T, class BR_T>
void simple_rnn_forward_record(const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[],
                               BR_T br[], typename CONFIG_T::accum_t sum_seq[], typename CONFIG_T::state_t h_seq[]) {
    constexpr int T = CONFIG_T::n_sequence;
    constexpr int F = CONFIG_T::n_in;
    constexpr int H = CONFIG_T::n_state;
    typedef typename CONFIG_T::accum_t acc_t;
    typedef typename CONFIG_T::state_t state_t;

    state_t h_state[H];
    DATA_T x_t[F];
    acc_t tmpres[H], tmpres_state[H], inputacc[H];
    for (int u = 0; u < H; u++) {
        h_state[u] = 0;
        h_seq[u] = 0;
    }
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < F; i++) {
            x_t[i] = data_in[t * F + i];
        }
        nnet::dense<DATA_T, acc_t, typename CONFIG_T::mult_config1>(x_t, tmpres, w, b);
        nnet::dense<state_t, acc_t, typename CONFIG_T::mult_config2>(h_state, tmpres_state, wr, br);
        for (int u = 0; u < H; u++) {
            inputacc[u] = tmpres[u] + tmpres_state[u];
            sum_seq[t * H + u] = inputacc[u];
        }
        CONFIG_T::template activation<acc_t, state_t, typename CONFIG_T::ACT_CONFIG_T>::activation(inputacc, h_state);
        for (int u = 0; u < H; u++) {
            h_seq[(t + 1) * H + u] = h_state[u];
        }
    }
}

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T, class W_T, class WR_T, class B_T, class BR_T>
void simple_rnn_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_sequence_out * CONFIG_T::n_state],
                         IN_GRAD_T grads_out[CONFIG_T::n_sequence * CONFIG_T::n_in],
                         const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[], BR_T br[],
                         bool apply_update, const HYPER_T &hyper) {
    constexpr int T = CONFIG_T::n_sequence;
    constexpr int F = CONFIG_T::n_in;
    constexpr int H = CONFIG_T::n_state;
    constexpr int T_OUT = CONFIG_T::n_sequence_out;
    static_assert(T_OUT == 1 || T_OUT == T, "n_sequence_out is 1 or n_sequence");
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::accum_t fwd_t;
    typedef typename CONFIG_T::state_t state_t;

    // phase 1: the forward of this sample
    static fwd_t sum_seq[T * H];
    static state_t h_seq[(T + 1) * H];
    simple_rnn_forward_record<CONFIG_T>(data_in, w, wr, b, br, sum_seq, h_seq);

    // phase 2: back-propagation through time
    static acc_t sum_w[F * H], sum_u[H * H], sum_b[H];
    acc_t dh[H];
    for (int u = 0; u < H; u++) {
        dh[u] = 0;
    }
    for (int t = T - 1; t >= 0; t--) {
        acc_t a[H];
        for (int u = 0; u < H; u++) {
            if (T_OUT > 1) {
                dh[u] += acc_t(grads_in[t * H + u]);
            } else if (t == T - 1) {
                dh[u] += acc_t(grads_in[u]);
            }
        }
        for (int u = 0; u < H; u++) {
            a[u] = acc_t(dh[u] * simple_rnn_backprop_detail::derivative<CONFIG_T::rnn_activation, acc_t>::of(
                                     acc_t(sum_seq[t * H + u]), acc_t(h_seq[(t + 1) * H + u])));
        }

        // the input gradient of this step
        if (CONFIG_T::needs_input_grad) {
            for (int i = 0; i < F; i++) {
                acc_t sum = 0;
                for (int u = 0; u < H; u++) {
                    sum += acc_t(acc_t(w[i * H + u]) * a[u]);
                }
                grads_out[t * F + i] = IN_GRAD_T(sum);
            }
        }

        if (CONFIG_T::trained) {
            for (int u = 0; u < H; u++) {
                sum_b[u] += a[u];
            }
            for (int i = 0; i < F; i++) {
                const acc_t x = acc_t(data_in[t * F + i]);
                for (int u = 0; u < H; u++) {
                    sum_w[i * H + u] += acc_t(x * a[u]);
                }
            }
            for (int k = 0; k < H; k++) {
                const acc_t h_prev = acc_t(h_seq[t * H + k]);
                for (int u = 0; u < H; u++) {
                    sum_u[k * H + u] += acc_t(h_prev * a[u]);
                }
            }
        }

        // the gradient of the state before this step
        for (int k = 0; k < H; k++) {
            acc_t sum = 0;
            for (int u = 0; u < H; u++) {
                sum += acc_t(acc_t(wr[k * H + u]) * a[u]);
            }
            dh[k] = sum;
        }
    }
    if (!CONFIG_T::trained) {
        return;
    }

    if (apply_update) {
        using namespace simple_rnn_backprop_detail;
        static acc_t grad_w[F * H], grad_u[H * H], grad_b[H], no_grad[H];
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, F * H, H>> optimizer_w;
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, H * H, H>> optimizer_u;
        average<CONFIG_T::batch_log2>(sum_w, grad_w, F * H);
        average<CONFIG_T::batch_log2>(sum_u, grad_u, H * H);
        average<CONFIG_T::batch_log2>(sum_b, grad_b, H);
        optimizer_w.update(w, b, grad_w, grad_b, hyper);
        optimizer_u.update(wr, br, grad_u, no_grad, hyper); // the recurrent bias br is zeros that Keras has not: not trained
    }
}

} // namespace nnet

#endif
