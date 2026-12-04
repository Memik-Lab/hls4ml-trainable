#ifndef NNET_MHA_H_
#define NNET_MHA_H_

// =============================================================================
// Multi-head self-attention, io_parallel, written for on-chip training.
//
// Keras semantics (keras.layers.MultiHeadAttention called as mha(x, x): query = key = value,
// no mask, no dropout), x of shape T x D:
//
//   Q = x Wq + bq,  K = x Wk + bk        (T x H*dk)
//   V = x Wv + bv                        (T x H*dv)
//   S_h = alpha * Q_h K_h^T,  alpha = 1/sqrt(dk)            (keras scales Q; same value)
//   P_h = softmax over each row of S_h                      (H x T x T)
//   O_h = P_h V_h                                           (T x H*dv)
//   y   = concat_h(O_h) Wo + bo                             (T x D)
//
// Weight layout: the keras kernels flattened row-major, i.e. plain dense matrices
//   wq/wk/wv [D x H*dk]: w[i*(H*dk) + h*dk + k]    (keras (D, H, dk))
//   wo       [H*dv x D]: w[(h*dv + k)*D + j]       (keras (H, dv, D))
//   bq/bk/bv [H*dk], bo [D]
// which is the n_in x n_out layout adam/sgd_update_row_throttled update in place.
//
// mha_forward_core() is the ONE implementation. The forward multiheadattention() calls it with local buffers; the backward
// kernel (autograd/mha_backprop.h) calls it again on the input the forward saw and reads the Q, K, V, P and O it records:
// the same code on the same values (the weights do not change between a sample's forward and its backward), so the backward
// differentiates through exactly what the forward computed.
//
// Softmax: subtract the row max, read exp(-d) for d = max - s from a table over [0, 2^exp_range_log2)
// indexed linearly (each entry is exp at its bin centre; beyond the range exp = 0), sum, and take
// ONE fixed-point reciprocal per row. hls4ml's softmax indexes its inverse table by the top bits of
// the sum, which is coarsest exactly where attention operates (sum close to 1 when one token
// dominates), and P feeds every product of the backward pass.
// =============================================================================

#include <cmath>

#include "autograd/stream_adapter.h"
#include "hls_stream.h"
#include "nnet_utils/nnet_common.h"
#include "nnet_utils/nnet_narrow.h" // narrow_cast: exact, narrower multiplier operands
#include "nnet_utils/nnet_types.h"

namespace nnet {

// 1/sqrt(n) at compile time (C++11 constexpr: one return statement, recursion). Newton's iteration
// from x0 = n converges to double precision well within 64 steps for any head size.
constexpr double mha_sqrt_newton(double x, double cur, int steps) {
    return steps == 0 ? cur : mha_sqrt_newton(x, 0.5 * (cur + x / cur), steps - 1);
}
constexpr double mha_inv_sqrt(unsigned n) { return 1.0 / mha_sqrt_newton((double)n, (double)n, 64); }

struct multiheadattention_config {
    static const unsigned seq_len = 1;        // T
    static const unsigned feature_dim = 1;    // D (input and output width)
    static const unsigned num_heads = 1;      // H
    static const unsigned head_dim_key = 1;   // dk
    static const unsigned head_dim_value = 1; // dv
    static const unsigned exp_table_size = 1024;
    static const unsigned exp_range_log2 = 4; // exp table covers max - s in [0, 16)
    static const unsigned reuse_factor = 1;

    typedef float weight_t;
    typedef float bias_t;
    typedef float accum_t;     // projection, score and combine accumulators
    typedef float qkv_t;       // stored Q, K, V
    typedef float score_t;     // scaled scores S (softmax input)
    typedef float exp_table_t; // exp(-d) table entries, in (0, 1]
    typedef float inv_t;       // 1 / row sum
    typedef float prob_t;      // attention probabilities P
    typedef float o_t;         // per-head outputs O (input of the output projection)
};

template <typename CONFIG_T> void mha_init_exp_table(typename CONFIG_T::exp_table_t table[CONFIG_T::exp_table_size]) {
    const double bins_per_unit = (double)CONFIG_T::exp_table_size / (double)(1u << CONFIG_T::exp_range_log2);
    for (unsigned i = 0; i < CONFIG_T::exp_table_size; i++) {
        table[i] = (typename CONFIG_T::exp_table_t)std::exp(-((double)i + 0.5) / bins_per_unit);
    }
}

// Softmax of every row of one head's T x T scores, s[t * T + u], given each row's maximum. The arithmetic
// of each row is that of a plain row softmax (subtract the max, exp from the table, sum in u order, one
// reciprocal, scale); each step is one pipelined pass over all rows, so the latency of a step -- above
// all the division -- is paid once per head rather than once per row (a row at a time, a row took
// ~170 cycles, 68 of them in a sequential divider).
template <typename CONFIG_T>
void mha_softmax_rows(const typename CONFIG_T::score_t s[CONFIG_T::seq_len * CONFIG_T::seq_len],
                      const typename CONFIG_T::score_t s_max[CONFIG_T::seq_len],
                      typename CONFIG_T::prob_t p[CONFIG_T::seq_len * CONFIG_T::seq_len]) {
    constexpr unsigned T = CONFIG_T::seq_len;
    constexpr unsigned BINS_PER_UNIT = CONFIG_T::exp_table_size >> CONFIG_T::exp_range_log2;
    static_assert((CONFIG_T::exp_table_size & (CONFIG_T::exp_table_size - 1)) == 0,
                  "mha: exp_table_size must be a power of two");
    static_assert(BINS_PER_UNIT >= 1, "mha: exp_table_size must be >= 2^exp_range_log2");

    using score_t = typename CONFIG_T::score_t;
    using exp_t = typename CONFIG_T::exp_table_t;
    using acc_t = typename CONFIG_T::accum_t;

#ifdef __HLS_SYN__
    bool initialized = false;
    exp_t exp_table[CONFIG_T::exp_table_size];
#else
    static bool initialized = false;
    static exp_t exp_table[CONFIG_T::exp_table_size];
#endif
    if (!initialized) {
        mha_init_exp_table<CONFIG_T>(exp_table);
        initialized = true;
    }

    exp_t e[T * T];
    acc_t sum[T]; // up to T: the exp table type only has to hold [0, 1]
    acc_t sum_run = 0;
SEXP_T:
    for (unsigned t = 0; t < T; t++) {
    SEXP:
        for (unsigned u = 0; u < T; u++) {
#pragma HLS PIPELINE II = 1
            const score_t d = s_max[t] - s[t * T + u];               // >= 0
            const unsigned idx = (unsigned)(d * (int)BINS_PER_UNIT); // floor (d >= 0)
            const exp_t ev = (idx < CONFIG_T::exp_table_size) ? exp_table[idx] : (exp_t)0;
            e[t * T + u] = ev;
            const acc_t base = (u == 0) ? (acc_t)0 : sum_run;
            sum_run = base + ev;
            if (u == T - 1)
                sum[t] = sum_run;
        }
    }

    // sum >= exp_table[0] = exp(-0.5/BINS_PER_UNIT) (the max element), so 1/sum <= ~1.
    typename CONFIG_T::inv_t inv[T];
SDIV:
    for (unsigned t = 0; t < T; t++) {
#pragma HLS PIPELINE II = 1
        inv[t] = (typename CONFIG_T::inv_t)(ap_ufixed<40, 2>(1.0) / sum[t]);
    }
SNORM_T:
    for (unsigned t = 0; t < T; t++) {
    SNORM:
        for (unsigned u = 0; u < T; u++) {
#pragma HLS PIPELINE II = 1
            p[t * T + u] = (typename CONFIG_T::prob_t)(e[t * T + u] * inv[t]);
        }
    }
}

// The single forward implementation; records Q, K, V, P, O for the backward pass.
template <class data_T, class res_T, typename CONFIG_T, class WQ, class BQ, class WK, class BK, class WV, class BV, class WO,
          class BO>
void mha_forward_core(const data_T x[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                      res_T y[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                      const WQ wq[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                      const BQ bq[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                      const WK wk[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                      const BK bk[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                      const WV wv[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                      const BV bv[CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                      const WO wo[CONFIG_T::num_heads * CONFIG_T::head_dim_value * CONFIG_T::feature_dim],
                      const BO bo[CONFIG_T::feature_dim],
                      typename CONFIG_T::qkv_t Q[CONFIG_T::seq_len * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                      typename CONFIG_T::qkv_t K[CONFIG_T::seq_len * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                      typename CONFIG_T::qkv_t V[CONFIG_T::seq_len * CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                      typename CONFIG_T::prob_t P[CONFIG_T::num_heads * CONFIG_T::seq_len * CONFIG_T::seq_len],
                      typename CONFIG_T::o_t O[CONFIG_T::seq_len * CONFIG_T::num_heads * CONFIG_T::head_dim_value]) {
    constexpr unsigned T = CONFIG_T::seq_len;
    constexpr unsigned D = CONFIG_T::feature_dim;
    constexpr unsigned H = CONFIG_T::num_heads;
    constexpr unsigned DK = CONFIG_T::head_dim_key;
    constexpr unsigned DV = CONFIG_T::head_dim_value;
    constexpr unsigned HK = H * DK;
    constexpr unsigned HV = H * DV;
    using acc_t = typename CONFIG_T::accum_t;
    using qkv_t = typename CONFIG_T::qkv_t;

// Storage: the token-major buffers (Q, K, V, O: T x features) are split cyclically over their
// feature index and each weight matrix over its output index, so one token's vector or one weight
// row comes out of the banks per cycle. multiheadattention_backpass uses the same split. With a
// plain 2-port RAM, the dot products below (8-30 terms unrolled under PIPELINE II=1) were
// port-bound to II 4-15.
#pragma HLS ARRAY_PARTITION variable = wq cyclic factor = HK
#pragma HLS ARRAY_PARTITION variable = wk cyclic factor = HK
#pragma HLS ARRAY_PARTITION variable = wv cyclic factor = HV
#pragma HLS ARRAY_PARTITION variable = wo cyclic factor = D
#pragma HLS ARRAY_PARTITION variable = Q cyclic factor = HK
#pragma HLS ARRAY_PARTITION variable = K cyclic factor = HK
#pragma HLS ARRAY_PARTITION variable = V cyclic factor = HV
#pragma HLS ARRAY_PARTITION variable = O cyclic factor = HV

    // Every output below is still the sum of the same terms in the same order as the plain formula
    // (bias first, then the reduction index ascending), so the values are unchanged; only the loop
    // nest differs. With the operands narrowed (nnet_narrow.h), x * w has exactly the accumulator's
    // fractional bits, so in the projections the running sum only saturates, no rounding, and is kept
    // in registers across the pipelined reduction loop.

    // ---- projections: Q = x Wq + bq, K = x Wk + bk, V = x Wv + bv (token-shared dense layers) ----
    acc_t bq_r[HK], bk_r[HK], bv_r[HV];
#pragma HLS ARRAY_PARTITION variable = bq_r complete
#pragma HLS ARRAY_PARTITION variable = bk_r complete
#pragma HLS ARRAY_PARTITION variable = bv_r complete
PROJ_B:
    for (unsigned j = 0; j < HK; j++) {
#pragma HLS PIPELINE II = 1
        bq_r[j] = (acc_t)bq[j];
        bk_r[j] = (acc_t)bk[j];
    }
PROJ_BV:
    for (unsigned j = 0; j < HV; j++) {
#pragma HLS PIPELINE II = 1
        bv_r[j] = (acc_t)bv[j];
    }
PROJ_T:
    for (unsigned t = 0; t < T; t++) {
        acc_t aq[HK], ak[HK], av[HV];
#pragma HLS ARRAY_PARTITION variable = aq complete
#pragma HLS ARRAY_PARTITION variable = ak complete
#pragma HLS ARRAY_PARTITION variable = av complete
        for (unsigned j = 0; j < HK; j++) {
            aq[j] = bq_r[j];
            ak[j] = bk_r[j];
        }
        for (unsigned j = 0; j < HV; j++)
            av[j] = bv_r[j];
        // folded by F (nnet_narrow.h, mac_fold): 1/F of the j per cycle, each multiply-accumulate unit serving F
        // accumulators in turn (each still sums its terms in i order)
        constexpr unsigned F = mac_fold2(HK, HV);
    PROJ_I:
        for (unsigned i = 0; i < D; i++) {
        PROJ_H:
            for (unsigned hh = 0; hh < F; hh++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = aq inter RAW distance = F true
#pragma HLS DEPENDENCE variable = ak inter RAW distance = F true
#pragma HLS DEPENDENCE variable = av inter RAW distance = F true
                // operands: the values (acc_t)x, (acc_t)w in their own widths
                const auto xv = narrow_cast<acc_t>(x[t * D + i]);
                for (unsigned jj = 0; jj < HK / F; jj++) {
                    const unsigned j = hh * (HK / F) + jj;
                    aq[j] += xv * narrow_cast<acc_t>(wq[i * HK + j]);
                    ak[j] += xv * narrow_cast<acc_t>(wk[i * HK + j]);
                }
                for (unsigned jj = 0; jj < HV / F; jj++) {
                    const unsigned j = hh * (HV / F) + jj;
                    av[j] += xv * narrow_cast<acc_t>(wv[i * HV + j]);
                }
            }
        }
        for (unsigned j = 0; j < HK; j++) {
            Q[t * HK + j] = (qkv_t)aq[j];
            K[t * HK + j] = (qkv_t)ak[j];
        }
        for (unsigned j = 0; j < HV; j++)
            V[t * HV + j] = (qkv_t)av[j];
    }

    // ---- scores, softmax, weighted sum of V, per head ----
    // constexpr forces the compiler to evaluate the Newton recursion; as a runtime call it reaches the
    // synthesis IR and csynth stops ("Recursive function calls are not supported").
    constexpr double ALPHA = mha_inv_sqrt(DK);
    const acc_t alpha = (acc_t)ALPHA;
HEAD:
    for (unsigned h = 0; h < H; h++) {
        // scores of all rows, and each row's maximum as the running max over u = 0..T-1
        typename CONFIG_T::score_t s[T * T], s_max[T];
        typename CONFIG_T::score_t m = 0;
    SCORE_T:
        for (unsigned t = 0; t < T; t++) {
        SCORE:
            for (unsigned u = 0; u < T; u++) {
#pragma HLS PIPELINE II = 1
                acc_t a = 0;
                for (unsigned k = 0; k < DK; k++)
                    a += narrow_cast<acc_t>(Q[t * HK + h * DK + k]) * narrow_cast<acc_t>(K[u * HK + h * DK + k]);
                const typename CONFIG_T::score_t sv = (typename CONFIG_T::score_t)(a * alpha);
                s[t * T + u] = sv;
                m = (u == 0 || sv > m) ? sv : m;
                if (u == T - 1)
                    s_max[t] = m;
            }
        }
        mha_softmax_rows<CONFIG_T>(s, s_max, &P[h * T * T]);

        // O_h[t] = sum_u P_h[t, u] V_h[u]. Here every add rounds (P has more fractional bits than the
        // accumulator), too slow for a one-cycle recurrence: u is the outer loop and the tokens t the
        // pipelined inner one, so each partial sum is revisited T iterations later. The partial sums are
        // in small RAMs, one per k and addressed by t: as registers, picking token t's out of T cost a
        // T-way multiplexer per sum (~11k LUT per layer in csynth). The first term starts from zero and
        // the last goes straight to O.
        acc_t ao[DV][T];
#pragma HLS ARRAY_PARTITION variable = ao complete dim = 1
#pragma HLS bind_storage variable = ao type = ram_2p impl = lutram
    COMB_U:
        for (unsigned u = 0; u < T; u++) {
        COMB_T:
            for (unsigned t = 0; t < T; t++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = ao inter false
                const auto p = narrow_cast<acc_t>(P[(h * T + t) * T + u]);
                for (unsigned k = 0; k < DV; k++) {
                    acc_t a = (u == 0) ? (acc_t)0 : ao[k][t];
                    a += p * narrow_cast<acc_t>(V[u * HV + h * DV + k]);
                    if (u == T - 1)
                        O[t * HV + h * DV + k] = (typename CONFIG_T::o_t)a;
                    else
                        ao[k][t] = a;
                }
            }
        }
    }

    // ---- output projection y = O Wo + bo (running sums in registers, as the projections) ----
    acc_t bo_r[D];
#pragma HLS ARRAY_PARTITION variable = bo_r complete
OUT_B:
    for (unsigned j = 0; j < D; j++) {
#pragma HLS PIPELINE II = 1
        bo_r[j] = (acc_t)bo[j];
    }
OUT_T:
    for (unsigned t = 0; t < T; t++) {
        acc_t ay[D];
#pragma HLS ARRAY_PARTITION variable = ay complete
        for (unsigned j = 0; j < D; j++)
            ay[j] = bo_r[j];
        // folded as the projections: 1/F of the j per cycle, each sum still in m order
        constexpr unsigned F = mac_fold(D);
    OUT_M:
        for (unsigned m = 0; m < HV; m++) {
        OUT_H:
            for (unsigned hh = 0; hh < F; hh++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = ay inter RAW distance = F true
                const auto ov = narrow_cast<acc_t>(O[t * HV + m]);
                for (unsigned jj = 0; jj < D / F; jj++) {
                    const unsigned j = hh * (D / F) + jj;
                    ay[j] += ov * narrow_cast<acc_t>(wo[m * D + j]);
                }
            }
        }
        for (unsigned j = 0; j < D; j++)
            y[t * D + j] = (res_T)ay[j];
    }
}

// Inference entry point (what the writer calls in the forward pass).
template <class data_T, class res_T, typename CONFIG_T, class WQ, class BQ, class WK, class BK, class WV, class BV, class WO,
          class BO>
void multiheadattention(const data_T x[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                        res_T y[CONFIG_T::seq_len * CONFIG_T::feature_dim],
                        const WQ wq[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                        const BQ bq[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                        const WK wk[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                        const BK bk[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                        const WV wv[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                        const BV bv[CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                        const WO wo[CONFIG_T::num_heads * CONFIG_T::head_dim_value * CONFIG_T::feature_dim],
                        const BO bo[CONFIG_T::feature_dim]) {
    typename CONFIG_T::qkv_t Q[CONFIG_T::seq_len * CONFIG_T::num_heads * CONFIG_T::head_dim_key];
    typename CONFIG_T::qkv_t K[CONFIG_T::seq_len * CONFIG_T::num_heads * CONFIG_T::head_dim_key];
    typename CONFIG_T::qkv_t V[CONFIG_T::seq_len * CONFIG_T::num_heads * CONFIG_T::head_dim_value];
    typename CONFIG_T::prob_t P[CONFIG_T::num_heads * CONFIG_T::seq_len * CONFIG_T::seq_len];
    typename CONFIG_T::o_t O[CONFIG_T::seq_len * CONFIG_T::num_heads * CONFIG_T::head_dim_value];
    mha_forward_core<data_T, res_T, CONFIG_T>(x, y, wq, bq, wk, bk, wv, bv, wo, bo, Q, K, V, P, O);
}

// io_stream: the same kernel behind a stream interface. Every token attends to all the others, so the tensor is buffered
// whole (a functional io_stream interface: upstream has no stream attention either).
template <class data_T, class res_T, typename CONFIG_T, class WQ, class BQ, class WK, class BK, class WV, class BV, class WO,
          class BO>
void multiheadattention(hls::stream<data_T> &data, hls::stream<res_T> &res,
                        const WQ wq[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                        const BQ bq[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                        const WK wk[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                        const BK bk[CONFIG_T::num_heads * CONFIG_T::head_dim_key],
                        const WV wv[CONFIG_T::feature_dim * CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                        const BV bv[CONFIG_T::num_heads * CONFIG_T::head_dim_value],
                        const WO wo[CONFIG_T::num_heads * CONFIG_T::head_dim_value * CONFIG_T::feature_dim],
                        const BO bo[CONFIG_T::feature_dim]) {
    typename data_T::value_type x[CONFIG_T::seq_len * CONFIG_T::feature_dim];
    typename res_T::value_type y[CONFIG_T::seq_len * CONFIG_T::feature_dim];
    autograd::stream_to_array<CONFIG_T::seq_len * CONFIG_T::feature_dim>(data, x);
    multiheadattention<typename data_T::value_type, typename res_T::value_type, CONFIG_T>(x, y, wq, bq, wk, bk, wv, bv, wo,
                                                                                          bo);
    autograd::array_to_stream<CONFIG_T::seq_len * CONFIG_T::feature_dim>(y, res);
}

} // namespace nnet

#endif
