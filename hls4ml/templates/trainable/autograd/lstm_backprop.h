#ifndef AUTOGRAD_LSTM_BACKPROP_H_
#define AUTOGRAD_LSTM_BACKPROP_H_

// Backward pass of an LSTM layer (back-propagation through time), io_parallel, and the batch-end update of its parameter
// arrays. Called once per sample with the gradient of the output: dL/dh_T of the last state (n_sequence_out = 1) or dL/dh_t
// of every step (return_sequences, n_sequence_out = n_sequence), injected at each reverse step. Keras semantics, gate order
// [i | f | g | o] (g the candidate, Keras' "c"), activations sigmoid (recurrent) and tanh, h_0 = s_0 = 0:
//
//   i = sig(W_i x + U_i h_prev + b_i)   f = sig(W_f x + U_f h_prev + b_f)   o = sig(W_o x + U_o h_prev + b_o)
//   g = tanh(W_g x + U_g h_prev + b_g)
//   s = g i + s_prev f        h = o tanh(s)
//
// The forward of the sample is run again from the saved input, step by step, with the pieces of upstream's own cell
// (nnet::lstm in nnet_recurrent.h): the two dense products with the layer's own mult configs, the layer's activation
// functors, the same cast of the states to the layer's result type, so the recorded gates and states are bit for bit those
// of the forward pass (lstm_forward_record is what the tests compare with nnet::lstm_stack). Then from t = T-1 down, with
// ta = tanh(s) and ds the gradient of the cell state carried back:
//
//   ds = ds_next + dh o (1 - ta^2)
//   a_o = dh ta o (1 - o)     a_i = ds g i (1 - i)     a_f = ds s_prev f (1 - f)     a_g = ds i (1 - g^2)     ds_next = ds f
//   dW += x (x) [a_i | a_f | a_g | a_o],   db += [a_i | a_f | a_g | a_o],   dx = W [a_i | a_f | a_g | a_o]
//   dU += h_prev (x) [a_i | a_f | a_g | a_o],   dh_prev = U [a_i | a_f | a_g | a_o]
//
// The recurrent bias is zeros that Keras' LSTM (one bias) has not: it is not trained. CONFIG_T is the training config struct
// of the layer, as for the GRU (gru_backprop.h): upstream's recurrent config with state_t, grad_t, in_grad_t, grad_accum_t,
// opt_m_t, opt_v_t, rule_t, trained, needs_input_grad and batch_log2; the latency strategy and Keras' activations only.

#include "autograd/fxp_utils.h"
#include "autograd/gru_backprop.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"
#include "nnet_utils/nnet_dense.h"
#include "nnet_utils/nnet_recurrent.h"

namespace nnet {

// the forward of a sample, recording per step the gates i, f, g, o, tanh of the cell state, and the states: s_seq[t] is
// s_{t-1} and h_seq[t] is h_{t-1} (both start at 0)
template <class CONFIG_T, class DATA_T, class W_T, class WR_T, class B_T, class BR_T>
void lstm_forward_record(const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[], BR_T br[],
                         typename CONFIG_T::accum_t i_seq[], typename CONFIG_T::accum_t f_seq[],
                         typename CONFIG_T::accum_t g_seq[], typename CONFIG_T::accum_t o_seq[],
                         typename CONFIG_T::accum_t ta_seq[], typename CONFIG_T::state_t s_seq[],
                         typename CONFIG_T::state_t h_seq[]) {
    constexpr int T = CONFIG_T::n_sequence;
    constexpr int F = CONFIG_T::n_in;
    constexpr int H = CONFIG_T::n_state;
    typedef typename CONFIG_T::accum_t acc_t;
    typedef typename CONFIG_T::state_t state_t;

    state_t h_state[H], s_state[H];
    DATA_T x_t[F];
    acc_t tmpres[4 * H], tmpres_state[4 * H], tmpres_ifo[3 * H], tmpres_c[H], inputacc_ifo[3 * H], inputacc_c[H], s_act[H];
    for (int u = 0; u < H; u++) {
        h_state[u] = 0;
        s_state[u] = 0;
        h_seq[u] = 0;
        s_seq[u] = 0;
    }
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < F; i++) {
            x_t[i] = data_in[t * F + i];
        }
        nnet::dense<DATA_T, acc_t, typename CONFIG_T::mult_config1>(x_t, tmpres, w, b);
        nnet::dense<state_t, acc_t, typename CONFIG_T::mult_config2>(h_state, tmpres_state, wr, br);
        for (int iacc = 0; iacc < 3 * H; iacc++) {
            int index = iacc;
            if (iacc > 2 * H - 1) {
                index = iacc + H;
            }
            inputacc_ifo[iacc] = tmpres[index] + tmpres_state[index];
        }
        for (int u = 0; u < H; u++) {
            inputacc_c[u] = tmpres[2 * H + u] + tmpres_state[2 * H + u];
        }
        CONFIG_T::template activation_recr<acc_t, acc_t, typename CONFIG_T::ACT_CONFIG_LSTM>::activation(inputacc_ifo,
                                                                                                         tmpres_ifo);
        CONFIG_T::template activation<acc_t, acc_t, typename CONFIG_T::ACT_CONFIG_T>::activation(inputacc_c, tmpres_c);
        for (int u = 0; u < H; u++) {
            s_state[u] = tmpres_c[u] * tmpres_ifo[u] + s_state[u] * tmpres_ifo[u + H];
        }
        CONFIG_T::template activation<state_t, acc_t, typename CONFIG_T::ACT_CONFIG_T>::activation(s_state, s_act);
        for (int u = 0; u < H; u++) {
            i_seq[t * H + u] = tmpres_ifo[u];
            f_seq[t * H + u] = tmpres_ifo[H + u];
            o_seq[t * H + u] = tmpres_ifo[2 * H + u];
            g_seq[t * H + u] = tmpres_c[u];
            ta_seq[t * H + u] = s_act[u];
            h_state[u] = tmpres_ifo[u + 2 * H] * s_act[u];
            h_seq[(t + 1) * H + u] = h_state[u];
            s_seq[(t + 1) * H + u] = s_state[u];
        }
    }
}

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T, class W_T, class WR_T, class B_T, class BR_T>
void lstm_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_sequence_out * CONFIG_T::n_state],
                   IN_GRAD_T grads_out[CONFIG_T::n_sequence * CONFIG_T::n_in],
                   const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[], BR_T br[],
                   bool apply_update, const HYPER_T &hyper) {
    constexpr int T = CONFIG_T::n_sequence;
    constexpr int F = CONFIG_T::n_in;
    constexpr int H = CONFIG_T::n_state;
    constexpr int G4 = 4 * H;
    constexpr int T_OUT = CONFIG_T::n_sequence_out;
    static_assert(T_OUT == 1 || T_OUT == T, "n_sequence_out is 1 or n_sequence");
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::accum_t fwd_t;
    typedef typename CONFIG_T::state_t state_t;

    // phase 1: the forward of this sample
    static fwd_t i_seq[T * H], f_seq[T * H], g_seq[T * H], o_seq[T * H], ta_seq[T * H];
    static state_t s_seq[(T + 1) * H], h_seq[(T + 1) * H];
    lstm_forward_record<CONFIG_T>(data_in, w, wr, b, br, i_seq, f_seq, g_seq, o_seq, ta_seq, s_seq, h_seq);

    // phase 2: back-propagation through time
    static acc_t sum_w[F * G4], sum_u[H * G4], sum_b[G4];
    acc_t dh[H], ds[H];
    for (int u = 0; u < H; u++) {
        dh[u] = 0;
        ds[u] = 0;
    }
    for (int t = T - 1; t >= 0; t--) {
        acc_t a_i[H], a_f[H], a_g[H], a_o[H], ds_next[H];
        for (int u = 0; u < H; u++) {
            if (T_OUT > 1) {
                dh[u] += acc_t(grads_in[t * H + u]);
            } else if (t == T - 1) {
                dh[u] += acc_t(grads_in[u]);
            }
        }
        for (int u = 0; u < H; u++) {
            const acc_t i = acc_t(i_seq[t * H + u]);
            const acc_t f = acc_t(f_seq[t * H + u]);
            const acc_t g = acc_t(g_seq[t * H + u]);
            const acc_t o = acc_t(o_seq[t * H + u]);
            const acc_t ta = acc_t(ta_seq[t * H + u]);
            const acc_t s_prev = acc_t(s_seq[t * H + u]);
            const acc_t ds_total = acc_t(ds[u] + acc_t(acc_t(dh[u] * o) * acc_t(acc_t(1) - acc_t(ta * ta))));
            a_o[u] = acc_t(acc_t(acc_t(dh[u] * ta) * o) * acc_t(acc_t(1) - o));
            a_i[u] = acc_t(acc_t(acc_t(ds_total * g) * i) * acc_t(acc_t(1) - i));
            a_f[u] = acc_t(acc_t(acc_t(ds_total * s_prev) * f) * acc_t(acc_t(1) - f));
            a_g[u] = acc_t(acc_t(ds_total * i) * acc_t(acc_t(1) - acc_t(g * g)));
            ds_next[u] = acc_t(ds_total * f);
        }

        // the input gradient of this step
        if (CONFIG_T::needs_input_grad) {
            for (int i = 0; i < F; i++) {
                acc_t sum = 0;
                for (int u = 0; u < H; u++) {
                    sum += acc_t(acc_t(w[i * G4 + u]) * a_i[u]);
                    sum += acc_t(acc_t(w[i * G4 + H + u]) * a_f[u]);
                    sum += acc_t(acc_t(w[i * G4 + 2 * H + u]) * a_g[u]);
                    sum += acc_t(acc_t(w[i * G4 + 3 * H + u]) * a_o[u]);
                }
                grads_out[t * F + i] = IN_GRAD_T(sum);
            }
        }

        if (CONFIG_T::trained) {
            for (int u = 0; u < H; u++) {
                sum_b[u] += a_i[u];
                sum_b[H + u] += a_f[u];
                sum_b[2 * H + u] += a_g[u];
                sum_b[3 * H + u] += a_o[u];
            }
            for (int i = 0; i < F; i++) {
                const acc_t x = acc_t(data_in[t * F + i]);
                for (int u = 0; u < H; u++) {
                    sum_w[i * G4 + u] += acc_t(x * a_i[u]);
                    sum_w[i * G4 + H + u] += acc_t(x * a_f[u]);
                    sum_w[i * G4 + 2 * H + u] += acc_t(x * a_g[u]);
                    sum_w[i * G4 + 3 * H + u] += acc_t(x * a_o[u]);
                }
            }
            for (int k = 0; k < H; k++) {
                const acc_t h_prev = acc_t(h_seq[t * H + k]);
                for (int u = 0; u < H; u++) {
                    sum_u[k * G4 + u] += acc_t(h_prev * a_i[u]);
                    sum_u[k * G4 + H + u] += acc_t(h_prev * a_f[u]);
                    sum_u[k * G4 + 2 * H + u] += acc_t(h_prev * a_g[u]);
                    sum_u[k * G4 + 3 * H + u] += acc_t(h_prev * a_o[u]);
                }
            }
        }

        // the gradients of the hidden and the cell state before this step
        for (int k = 0; k < H; k++) {
            acc_t sum = 0;
            for (int u = 0; u < H; u++) {
                sum += acc_t(acc_t(wr[k * G4 + u]) * a_i[u]);
                sum += acc_t(acc_t(wr[k * G4 + H + u]) * a_f[u]);
                sum += acc_t(acc_t(wr[k * G4 + 2 * H + u]) * a_g[u]);
                sum += acc_t(acc_t(wr[k * G4 + 3 * H + u]) * a_o[u]);
            }
            dh[k] = sum;
            ds[k] = ds_next[k];
        }
    }
    if (!CONFIG_T::trained) {
        return;
    }

    if (apply_update) {
        using namespace gru_backprop_detail;
        static acc_t grad_w[F * G4], grad_u[H * G4], grad_b[G4],
            grad_br[G4]; // grad_br stays zero: no recurrent bias in Keras
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, F * G4, G4>> optimizer_w;
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, H * G4, G4>> optimizer_u;
        average<CONFIG_T::batch_log2>(sum_w, grad_w, F * G4);
        average<CONFIG_T::batch_log2>(sum_u, grad_u, H * G4);
        average<CONFIG_T::batch_log2>(sum_b, grad_b, G4);
        optimizer_w.update(w, b, grad_w, grad_b, hyper);
        optimizer_u.update(wr, br, grad_u, grad_br, hyper);
    }
}

} // namespace nnet

#endif
