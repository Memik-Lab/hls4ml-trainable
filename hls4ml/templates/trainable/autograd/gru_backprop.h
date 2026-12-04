#ifndef AUTOGRAD_GRU_BACKPROP_H_
#define AUTOGRAD_GRU_BACKPROP_H_

// Backward pass of a GRU layer (back-propagation through time), io_parallel, and the batch-end update of its four parameter
// arrays. Called once per sample with the gradient of the output: dL/dh_T of the last state (n_sequence_out = 1) or dL/dh_t
// of every step (return_sequences, n_sequence_out = n_sequence), injected at each reverse step. Keras semantics, gate order
// [z | r | h], activations sigmoid (recurrent) and tanh, h_0 = 0:
//
//   z  = sig(W_z x + b_z + U_z h_prev + br_z)          r = sig(W_r x + b_r + U_r h_prev + br_r)
//   reset_after (Keras' default):   p = U_h h_prev + br_h,        hh = tanh(W_h x + b_h + r p)
//   not reset_after:                m = r h_prev,  p = U_h m + br_h,  hh = tanh(W_h x + b_h + p)
//   h  = hh (1 - z) + h_prev z
//
// The forward of the sample is run again from the saved input, step by step, with the pieces upstream's own cell (nnet::gru
// in nnet_recurrent.h) is made of -- the two dense products with the layer's own mult configs, the layer's activation
// functors, nnet::gru_candidate_recurrent, the same cast of the state to the layer's result type -- so that the recorded
// z, r, hh, p and h are bit for bit those of the forward pass (gru_forward_record is what the tests compare with
// nnet::gru_stack). Then, from t = T-1 down:
//
//   dz = dh (h_prev - hh)     dhh = dh (1 - z)     a_h = dhh (1 - hh^2)     a_z = dz z (1 - z)
//   reset_after:      dr = a_h p,    a_hr = a_h r,                     dh_prev = dh z + U_z a_z + U_r a_r + U_h a_hr
//   not reset_after:  dm = U_h a_h,  dr = dm h_prev,                   dh_prev = dh z + U_z a_z + U_r a_r + dm r
//   a_r = dr r (1 - r)
//   dW += x (x) [a_z | a_r | a_h],  db += [a_z | a_r | a_h],  dx = W [a_z | a_r | a_h]
//   dU += h_prev (x) [a_z | a_r | a_hr],  dbr += [a_z | a_r | a_hr]        (not reset_after: the h block of dU is m (x) a_h,
//                                                                            and br is zeros that Keras does not have: not
//                                                                            trained)
//
// CONFIG_T is the training config struct of the layer: upstream's recurrent config (n_in, n_state, n_sequence,
// n_sequence_out, reset_after, pytorch_order, mult_config1, mult_config2, ACT_CONFIG_GRU, ACT_CONFIG_T, activation and
// activation_recr, and the types accum_t, weight_t, ...) with state_t (the layer's result type, in which the state is held),
// grad_t, in_grad_t, grad_accum_t, opt_m_t, opt_v_t, rule_t, trained, needs_input_grad and batch_log2. Weights are in Keras'
// order (the latency strategy; the Resource strategy has another forward cell and is refused).

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"
#include "nnet_utils/nnet_dense.h"
#include "nnet_utils/nnet_recurrent.h"

namespace nnet {

namespace gru_backprop_detail {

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

} // namespace gru_backprop_detail

// the forward of a sample, recording per step z, r, hh, p (= U_h h_prev + br_h, before the reset gate r), the product m = r
// h_prev (the input of the candidate's recurrent dense layer when not reset_after) and the state h (h_seq[t] is h_{t-1},
// h_seq[0] = 0)
template <class CONFIG_T, class DATA_T, class W_T, class WR_T, class B_T, class BR_T>
void gru_forward_record(const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[], BR_T br[],
                        typename CONFIG_T::accum_t z_seq[], typename CONFIG_T::accum_t r_seq[],
                        typename CONFIG_T::accum_t hh_seq[], typename CONFIG_T::accum_t p_seq[],
                        typename CONFIG_T::state_t m_seq[], typename CONFIG_T::state_t h_seq[]) {
    constexpr int T = CONFIG_T::n_sequence;
    constexpr int F = CONFIG_T::n_in;
    constexpr int H = CONFIG_T::n_state;
    static_assert(!CONFIG_T::pytorch_order, "gru_backpass assumes Keras' gate order [z|r|h]");
    typedef typename CONFIG_T::accum_t acc_t;
    typedef typename CONFIG_T::state_t state_t;

    state_t h_state[H];
    DATA_T x_t[F];
    acc_t tmpres[3 * H], tmpres_state_zr[3 * H], tmpres_state_h[H], tmpres_zr[2 * H], tmpres_h[H], inputacc_zr[2 * H],
        inputacc_h[H];
    for (int u = 0; u < H; u++) {
        h_state[u] = 0;
        h_seq[u] = 0;
    }
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < F; i++) {
            x_t[i] = data_in[t * F + i];
        }
        nnet::dense<DATA_T, acc_t, typename CONFIG_T::mult_config1>(x_t, tmpres, w, b);
        nnet::dense<state_t, acc_t, typename CONFIG_T::mult_config2>(h_state, tmpres_state_zr, wr, br);
        for (int j = 0; j < 2 * H; j++) {
            inputacc_zr[j] = tmpres[j] + tmpres_state_zr[j];
        }
        CONFIG_T::template activation_recr<acc_t, acc_t, typename CONFIG_T::ACT_CONFIG_GRU>::activation(inputacc_zr,
                                                                                                        tmpres_zr);
        nnet::gru_candidate_recurrent<state_t, CONFIG_T>(h_state, tmpres_zr, tmpres_state_zr, wr, br, tmpres_state_h);
        for (int u = 0; u < H; u++) {
            p_seq[t * H + u] = tmpres_state_zr[2 * H + u];             // U_h h_prev + br_h (the cell multiplies it by r)
            m_seq[t * H + u] = state_t(tmpres_zr[H + u] * h_state[u]); // as the cell's h_reset
            inputacc_h[u] = tmpres[2 * H + u] + tmpres_state_h[u];
        }
        CONFIG_T::template activation<acc_t, acc_t, typename CONFIG_T::ACT_CONFIG_T>::activation(inputacc_h, tmpres_h);
        for (int u = 0; u < H; u++) {
            z_seq[t * H + u] = tmpres_zr[u];
            r_seq[t * H + u] = tmpres_zr[H + u];
            hh_seq[t * H + u] = tmpres_h[u];
            h_state[u] = (state_t)(tmpres_h[u] * (1 - tmpres_zr[u]) + h_state[u] * tmpres_zr[u]);
            h_seq[(t + 1) * H + u] = h_state[u];
        }
    }
}

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T, class W_T, class WR_T, class B_T, class BR_T>
void gru_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_sequence_out * CONFIG_T::n_state],
                  IN_GRAD_T grads_out[CONFIG_T::n_sequence * CONFIG_T::n_in],
                  const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[], BR_T br[],
                  bool apply_update, const HYPER_T &hyper) {
    constexpr int T = CONFIG_T::n_sequence;
    constexpr int F = CONFIG_T::n_in;
    constexpr int H = CONFIG_T::n_state;
    constexpr int G3 = 3 * H;
    constexpr int T_OUT = CONFIG_T::n_sequence_out;
    static_assert(T_OUT == 1 || T_OUT == T, "n_sequence_out is 1 or n_sequence");
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::accum_t fwd_t;
    typedef typename CONFIG_T::state_t state_t;

    // phase 1: the forward of this sample
    static fwd_t z_seq[T * H], r_seq[T * H], hh_seq[T * H], p_seq[T * H];
    static state_t m_seq[T * H], h_seq[(T + 1) * H];
    gru_forward_record<CONFIG_T>(data_in, w, wr, b, br, z_seq, r_seq, hh_seq, p_seq, m_seq, h_seq);

    // phase 2: back-propagation through time
    static acc_t sum_w[F * G3], sum_u[H * G3], sum_b[G3], sum_br[G3];
    acc_t dh[H];
    for (int u = 0; u < H; u++) {
        dh[u] = 0;
    }
    for (int t = T - 1; t >= 0; t--) {
        acc_t a_z[H], a_r[H], a_h[H], a_hr[H], dm[H];
        for (int u = 0; u < H; u++) {
            if (T_OUT > 1) {
                dh[u] += acc_t(grads_in[t * H + u]);
            } else if (t == T - 1) {
                dh[u] += acc_t(grads_in[u]);
            }
        }
        for (int u = 0; u < H; u++) {
            const acc_t z = acc_t(z_seq[t * H + u]);
            const acc_t r = acc_t(r_seq[t * H + u]);
            const acc_t hh = acc_t(hh_seq[t * H + u]);
            const acc_t h_prev = acc_t(h_seq[t * H + u]);
            const acc_t dz = acc_t(dh[u] * acc_t(h_prev - hh));
            const acc_t dhh = acc_t(dh[u] * acc_t(acc_t(1) - z));
            const acc_t ah = acc_t(dhh * acc_t(acc_t(1) - acc_t(hh * hh)));
            a_h[u] = ah;
            a_z[u] = acc_t(acc_t(dz * z) * acc_t(acc_t(1) - z));
            a_hr[u] = acc_t(ah * r);
        }
        if (CONFIG_T::reset_after) {
            for (int u = 0; u < H; u++) {
                const acc_t r = acc_t(r_seq[t * H + u]);
                const acc_t dr = acc_t(a_h[u] * acc_t(p_seq[t * H + u]));
                a_r[u] = acc_t(acc_t(dr * r) * acc_t(acc_t(1) - r));
            }
        } else {
            for (int k = 0; k < H; k++) {
                acc_t sum = 0;
                for (int u = 0; u < H; u++) {
                    sum += acc_t(acc_t(wr[k * G3 + 2 * H + u]) * a_h[u]);
                }
                dm[k] = sum;
            }
            for (int u = 0; u < H; u++) {
                const acc_t r = acc_t(r_seq[t * H + u]);
                const acc_t dr = acc_t(dm[u] * acc_t(h_seq[t * H + u]));
                a_r[u] = acc_t(acc_t(dr * r) * acc_t(acc_t(1) - r));
            }
        }

        // the input gradient of this step
        if (CONFIG_T::needs_input_grad) {
            for (int i = 0; i < F; i++) {
                acc_t sum = 0;
                for (int u = 0; u < H; u++) {
                    sum += acc_t(acc_t(w[i * G3 + u]) * a_z[u]);
                    sum += acc_t(acc_t(w[i * G3 + H + u]) * a_r[u]);
                    sum += acc_t(acc_t(w[i * G3 + 2 * H + u]) * a_h[u]);
                }
                grads_out[t * F + i] = IN_GRAD_T(sum);
            }
        }

        if (CONFIG_T::trained) {
            for (int u = 0; u < H; u++) {
                sum_b[u] += a_z[u];
                sum_b[H + u] += a_r[u];
                sum_b[2 * H + u] += a_h[u];
                if (CONFIG_T::reset_after) { // without reset_after the recurrent bias is zeros that Keras has not: not
                                             // trained
                    sum_br[u] += a_z[u];
                    sum_br[H + u] += a_r[u];
                    sum_br[2 * H + u] += a_hr[u];
                }
            }
            for (int i = 0; i < F; i++) {
                const acc_t x = acc_t(data_in[t * F + i]);
                for (int u = 0; u < H; u++) {
                    sum_w[i * G3 + u] += acc_t(x * a_z[u]);
                    sum_w[i * G3 + H + u] += acc_t(x * a_r[u]);
                    sum_w[i * G3 + 2 * H + u] += acc_t(x * a_h[u]);
                }
            }
            for (int k = 0; k < H; k++) {
                const acc_t h_prev = acc_t(h_seq[t * H + k]);
                const acc_t m = acc_t(m_seq[t * H + k]);
                for (int u = 0; u < H; u++) {
                    sum_u[k * G3 + u] += acc_t(h_prev * a_z[u]);
                    sum_u[k * G3 + H + u] += acc_t(h_prev * a_r[u]);
                    sum_u[k * G3 + 2 * H + u] +=
                        acc_t((CONFIG_T::reset_after ? h_prev : m) * (CONFIG_T::reset_after ? a_hr[u] : a_h[u]));
                }
            }
        }

        // the gradient of the state before this step
        for (int k = 0; k < H; k++) {
            const acc_t z = acc_t(z_seq[t * H + k]);
            acc_t sum = acc_t(dh[k] * z);
            for (int u = 0; u < H; u++) {
                sum += acc_t(acc_t(wr[k * G3 + u]) * a_z[u]);
                sum += acc_t(acc_t(wr[k * G3 + H + u]) * a_r[u]);
                if (CONFIG_T::reset_after) {
                    sum += acc_t(acc_t(wr[k * G3 + 2 * H + u]) * a_hr[u]);
                }
            }
            if (!CONFIG_T::reset_after) {
                sum += acc_t(dm[k] * acc_t(r_seq[t * H + k]));
            }
            dh[k] = sum;
        }
    }
    if (!CONFIG_T::trained) {
        return;
    }

    if (apply_update) {
        using namespace gru_backprop_detail;
        static acc_t grad_w[F * G3], grad_u[H * G3], grad_b[G3], grad_br[G3];
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, F * G3, G3>> optimizer_w;
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, H * G3, G3>> optimizer_u;
        average<CONFIG_T::batch_log2>(sum_w, grad_w, F * G3);
        average<CONFIG_T::batch_log2>(sum_u, grad_u, H * G3);
        average<CONFIG_T::batch_log2>(sum_b, grad_b, G3);
        average<CONFIG_T::batch_log2>(sum_br, grad_br, G3);
        optimizer_w.update(w, b, grad_w, grad_b, hyper);
        optimizer_u.update(wr, br, grad_u, grad_br, hyper);
    }
}

} // namespace nnet

#endif
