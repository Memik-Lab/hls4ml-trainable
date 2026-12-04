#ifndef AUTOGRAD_MHA_BACKPROP_H_
#define AUTOGRAD_MHA_BACKPROP_H_

// Backward pass of multi-head self-attention (nnet_utils/nnet_mha.h), io_parallel, and the batch-end update of its four
// projections. Called once per sample with g = dL/dy (T x D); the forward is run again on the saved input with the forward's
// own code (mha_forward_core), so Q, K, V, P (the attention probabilities) and O are bit for bit those of the forward pass.
//
//   dWo += O^T G,   dbo += sum_t G,   dO = G Wo^T                                (split per head)
//   dV_h = P_h^T dO_h,   dP_h = dO_h V_h^T
//   delta_h[t] = dO_h[t] . O_h[t]          (= sum_u dP_h[t,u] P_h[t,u]: only the stored P, no exponential in the backward)
//   dS_h = P_h .* (dP_h - delta_h)
//   dQ_h = alpha dS_h K_h,   dK_h = alpha dS_h^T Q_h                              alpha = 1 / sqrt(dk)
//   dWq += X^T dQ,  dbq += sum_t dQ,  (V likewise),  dWk += X^T dK
//   dX   = dQ Wq^T + dK Wk^T + dV Wv^T                                           (only when needs_input_grad)
//
// The key bias is not trained: adding bk shifts every score of a row by the same amount, which the softmax ignores, so
// dL/dbk is identically zero; it goes to the optimizer with a zero gradient, which leaves it unchanged. At the last sample
// of a batch (apply_update) the sums are averaged with a rounded shift by batch_log2, cleared and handed to one optimizer
// per projection (each keeps the state of its rule, see optimizer.h). Sums and products are formed in grad_accum_t.
//
// CONFIG_T is the training config struct of the layer: the forward config (seq_len, feature_dim, num_heads, head_dim_key,
// head_dim_value and the types of nnet_mha.h) with grad_t, in_grad_t, grad_accum_t, opt_m_t, opt_v_t, rule_t, trained,
// needs_input_grad, batch_log2. A frozen layer (trained = false) only passes the gradient through.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"
#include "nnet_utils/nnet_mha.h"

namespace nnet {

namespace mha_backprop_detail {

// the config of one projection for its optimizer: the counts of its weights and biases
template <class CONFIG_T, int N_WEIGHTS, int N_BIAS> struct sized : CONFIG_T {
    static const int n_weights = N_WEIGHTS;
    static const int n_bias = N_BIAS;
    static const int n_rows = N_BIAS;
};

// the batch average of a sum (a rounded shift by batch_log2), after which the sum is cleared
template <int BATCH_LOG2, class ACC_T> void average(ACC_T *sum, ACC_T *grad, int n) {
    for (int k = 0; k < n; k++) {
        grad[k] = autograd::rshift_round_sat(sum[k], BATCH_LOG2);
        sum[k] = 0;
    }
}

} // namespace mha_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T, class WQ, class BQ, class WK, class BK, class WV,
          class BV, class WO, class BO>
void multiheadattention_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                                 IN_GRAD_T grads_out[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                                 const DATA_T data_in[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                                 WQ wq[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                 BQ bq[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                 WK wk[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                 BK bk[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                                 WV wv[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                                 BV bv[CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                                 WO wo[CONFIG_T::num_heads * CONFIG_T::head_dim_value * CONFIG_T::feature_dim],
                                 BO bo[CONFIG_T::feature_dim], bool apply_update, const HYPER_T &hyper) {
    constexpr int T = CONFIG_T::seq_len;
    constexpr int D = CONFIG_T::feature_dim;
    constexpr int H = CONFIG_T::num_heads;
    constexpr int DK = CONFIG_T::head_dim_key;
    constexpr int DV = CONFIG_T::head_dim_value;
    constexpr int HK = H * DK;
    constexpr int HV = H * DV;
    typedef typename CONFIG_T::grad_accum_t acc_t;

    // the forward of this sample: Q, K, V, P and O as the forward pass computed them
    static typename CONFIG_T::qkv_t Q[T * HK], K[T * HK], V[T * HV];
    static typename CONFIG_T::prob_t P[H * T * T];
    static typename CONFIG_T::o_t O[T * HV];
    static typename CONFIG_T::accum_t y_unused[T * D];
    mha_forward_core<DATA_T, typename CONFIG_T::accum_t, CONFIG_T>(data_in, y_unused, wq, bq, wk, bk, wv, bv, wo, bo, Q, K,
                                                                   V, P, O);

    // ---- output projection: dWo, dbo, dO ----
    static acc_t dO[T * HV];
    for (int t = 0; t < T; t++) {
        for (int m = 0; m < HV; m++) {
            acc_t sum = 0;
            for (int j = 0; j < D; j++) {
                sum += acc_t(acc_t(wo[m * D + j]) * acc_t(grads_in[t * D + j]));
            }
            dO[t * HV + m] = sum;
        }
    }

    // ---- attention, per head: dV, dS, dQ, dK ----
    constexpr double ALPHA = mha_inv_sqrt(DK);
    const acc_t alpha = acc_t(ALPHA);
    static acc_t dQ[T * HK], dK[T * HK], dV[T * HV];
    for (int h = 0; h < H; h++) {
        acc_t dS[T * T];
        for (int t = 0; t < T; t++) {
            acc_t delta = 0;
            for (int k = 0; k < DV; k++) {
                delta += acc_t(dO[t * HV + h * DV + k] * acc_t(O[t * HV + h * DV + k]));
            }
            for (int u = 0; u < T; u++) {
                acc_t dp = 0;
                for (int k = 0; k < DV; k++) {
                    dp += acc_t(dO[t * HV + h * DV + k] * acc_t(V[u * HV + h * DV + k]));
                }
                dS[t * T + u] = acc_t(acc_t(P[(h * T + t) * T + u]) * acc_t(dp - delta));
            }
        }
        for (int u = 0; u < T; u++) {
            for (int k = 0; k < DV; k++) {
                acc_t sum = 0;
                for (int t = 0; t < T; t++) {
                    sum += acc_t(acc_t(P[(h * T + t) * T + u]) * dO[t * HV + h * DV + k]);
                }
                dV[u * HV + h * DV + k] = sum;
            }
        }
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < DK; k++) {
                acc_t sum_q = 0, sum_k = 0;
                for (int u = 0; u < T; u++) {
                    sum_q += acc_t(dS[t * T + u] * acc_t(K[u * HK + h * DK + k]));
                    sum_k += acc_t(dS[u * T + t] * acc_t(Q[u * HK + h * DK + k]));
                }
                dQ[t * HK + h * DK + k] = acc_t(alpha * sum_q);
                dK[t * HK + h * DK + k] = acc_t(alpha * sum_k);
            }
        }
    }

    // ---- input gradient: dX = dQ Wq^T + dK Wk^T + dV Wv^T ----
    if (CONFIG_T::needs_input_grad) {
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < D; i++) {
                acc_t sum = 0;
                for (int j = 0; j < HK; j++) {
                    sum += acc_t(acc_t(wq[i * HK + j]) * dQ[t * HK + j]);
                    sum += acc_t(acc_t(wk[i * HK + j]) * dK[t * HK + j]);
                }
                for (int j = 0; j < HV; j++) {
                    sum += acc_t(acc_t(wv[i * HV + j]) * dV[t * HV + j]);
                }
                grads_out[t * D + i] = IN_GRAD_T(sum);
            }
        }
    }
    if (!CONFIG_T::trained) {
        return;
    }

    // ---- gradients of the parameters, summed over the tokens and the batch ----
    static acc_t sum_wq[D * HK], sum_bq[HK], sum_wk[D * HK], sum_wv[D * HV], sum_bv[HV], sum_wo[HV * D], sum_bo[D];
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < D; i++) {
            const acc_t x = acc_t(data_in[t * D + i]);
            for (int j = 0; j < HK; j++) {
                sum_wq[i * HK + j] += acc_t(x * dQ[t * HK + j]);
                sum_wk[i * HK + j] += acc_t(x * dK[t * HK + j]);
            }
            for (int j = 0; j < HV; j++) {
                sum_wv[i * HV + j] += acc_t(x * dV[t * HV + j]);
            }
        }
        for (int j = 0; j < HK; j++) {
            sum_bq[j] += dQ[t * HK + j];
        }
        for (int j = 0; j < HV; j++) {
            sum_bv[j] += dV[t * HV + j];
        }
        for (int m = 0; m < HV; m++) {
            for (int j = 0; j < D; j++) {
                sum_wo[m * D + j] += acc_t(acc_t(O[t * HV + m]) * acc_t(grads_in[t * D + j]));
            }
        }
        for (int j = 0; j < D; j++) {
            sum_bo[j] += acc_t(grads_in[t * D + j]);
        }
    }

    if (apply_update) {
        using namespace mha_backprop_detail;
        static acc_t grad_wq[D * HK], grad_bq[HK], grad_wk[D * HK], grad_bk[HK], grad_wv[D * HV], grad_bv[HV],
            grad_wo[HV * D], grad_bo[D];
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, D * HK, HK>> optimizer_q;
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, D * HK, HK>> optimizer_k;
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, D * HV, HV>> optimizer_v;
        static autograd::Optimizer<typename CONFIG_T::rule_t, sized<CONFIG_T, HV * D, D>> optimizer_o;
        average<CONFIG_T::batch_log2>(sum_wq, grad_wq, D * HK);
        average<CONFIG_T::batch_log2>(sum_bq, grad_bq, HK);
        average<CONFIG_T::batch_log2>(sum_wk, grad_wk, D * HK);
        average<CONFIG_T::batch_log2>(sum_wv, grad_wv, D * HV);
        average<CONFIG_T::batch_log2>(sum_bv, grad_bv, HV);
        average<CONFIG_T::batch_log2>(sum_wo, grad_wo, HV * D);
        average<CONFIG_T::batch_log2>(sum_bo, grad_bo, D);
        optimizer_q.update(wq, bq, grad_wq, grad_bq, hyper);
        optimizer_k.update(wk, bk, grad_wk, grad_bk, hyper); // grad_bk is zero (see above)
        optimizer_v.update(wv, bv, grad_wv, grad_bv, hyper);
        optimizer_o.update(wo, bo, grad_wo, grad_bo, hyper);
    }
}

} // namespace nnet

#endif
