#ifndef NNET_LAYERNORM_TRAIN_H_
#define NNET_LAYERNORM_TRAIN_H_

// =============================================================================
// Layer normalization, io_parallel, written for on-chip training.
//
// Keras semantics (keras.layers.LayerNormalization(axis=-1), no RMS scaling), x of shape T x D,
// normalized over the D features of every token t:
//
//   mu_t  = mean_i x[t,i]
//   var_t = mean_i (x[t,i] - mu_t)^2                 (population variance)
//   r_t   = 1 / sqrt(var_t + epsilon)
//   xh    = (x[t,i] - mu_t) * r_t                    |xh| <= sqrt(D) by construction
//   y     = scale[i] * xh + bias[i]                  (keras' gamma and beta)
//
// layernorm_core() is the ONE implementation. The forward layernormalization() calls it with local buffers; the backward
// kernel (autograd/layernorm_backprop.h) calls it again on the input the forward saw and reads the xh and r it produces:
// the same code on the same values, so they are the very ones of the forward pass (bit for bit).
//
// The square root is the exact digit-by-digit integer square root of the fixed-point variance (floor, to
// SQRT_F fractional bits) and r = 1/sqrt a restoring long division, floor(2^K / sqrt) -- the bits ap_fixed's
// operator/ gives (checked on 2M random values). Both are integer arithmetic only, so C simulation and the RTL
// give the same bits, and both produce one bit per cycle: a token's r takes ~100 cycles on one subtractor
// each, where a pipelined (unrolled) square root and divider cost ~28k LUT per layer in csynth.
// =============================================================================

#include "ap_fixed.h"
#include "autograd/stream_adapter.h"
#include "hls_stream.h"
#include "nnet_utils/nnet_common.h"
#include "nnet_utils/nnet_types.h"

namespace nnet {

struct layernormalization_config {
    static const unsigned seq_len = 1; // T
    static const unsigned n_in = 1;    // D
    static constexpr double epsilon = 1e-3;
    static const unsigned reuse_factor = 1;

    typedef float scale_t; // gamma
    typedef float bias_t;  // beta
    typedef float accum_t; // token sums, x - mu, sum of squares, var + epsilon (signed)
    typedef float xhat_t;  // normalized input xh
    typedef float inv_t;   // r = 1 / sqrt(var + epsilon)
};

constexpr int ln_log2(unsigned n) { return n <= 1 ? 0 : 1 + ln_log2(n >> 1); }

// floor(sqrt(n)) of an NB-bit unsigned integer, one result bit per iteration (binary digit-by-digit).
template <int NB> ap_uint<NB / 2> ln_isqrt(ap_uint<NB> n) {
    static_assert(NB % 2 == 0, "ln_isqrt: even width");
    ap_uint<NB> op = n, res = 0;
    ap_uint<NB> one = ap_uint<NB>(1) << (NB - 2);
ISQRT:
    for (int k = 0; k < NB / 2; k++) {
#pragma HLS PIPELINE II = 1
        const ap_uint<NB> trial = res + one;
        if (op >= trial) {
            op -= trial;
            res = (res >> 1) + one;
        } else {
            res = res >> 1;
        }
        one = one >> 2;
    }
    return (ap_uint<NB / 2>)res;
}

// floor(2^K / s) for s > 0, restoring long division one quotient bit per iteration.
template <int SB, int K> ap_uint<K + 1> ln_recip_bits(ap_uint<SB> s) {
    ap_uint<SB + 1> rem = 1; // the numerator 2^K: its leading 1, then K zeros shifted in
    ap_uint<K + 1> q = 0;
RECIP:
    for (int k = 0; k < K; k++) {
#pragma HLS PIPELINE II = 1
        rem = rem << 1;
        q = q << 1;
        if (rem >= s) {
            rem -= s;
            q[0] = 1;
        }
    }
    return q;
}

// r = 1 / sqrt(v) for v > 0 held in accum_t. sqrt(v) keeps SQRT_F fractional bits (v's own fraction
// rounded up to even, then halved, plus 8), so its relative error is below 2^-SQRT_F / sqrt(epsilon).
template <typename CONFIG_T> typename CONFIG_T::inv_t ln_inv_sqrt(typename CONFIG_T::accum_t v) {
    using accum_t = typename CONFIG_T::accum_t;
    constexpr int W = accum_t::width, I = accum_t::iwidth, F = W - I;
    constexpr int SQRT_F = (F + 1) / 2 + 8;
    constexpr int SHIFT = 2 * SQRT_F - F; // >= 16: n = v * 2^(2 SQRT_F)
    constexpr int NB = (W + SHIFT + 1) / 2 * 2;
    const ap_ufixed<W, I> vu = v; // v > 0 (var + epsilon)
    ap_uint<W> raw = vu.range(W - 1, 0);
    const ap_uint<NB> n = ((ap_uint<NB>)raw) << SHIFT;
    const ap_uint<NB / 2> sigma = ln_isqrt<NB>(n); // sqrt(v) * 2^SQRT_F
    // 1/sqrt(v) with 40 fractional bits: floor(2^(40 + SQRT_F) / sigma), as ap_ufixed<48, 8>(1.0) / sqrt(v)
    constexpr int K = 40 + SQRT_F;
    ap_ufixed<K + 1, SQRT_F + 1> q;
    q.range(K, 0) = ln_recip_bits<NB / 2, K>(sigma);
    return (typename CONFIG_T::inv_t)q;
}

// The single forward implementation; records xh and r for the backward pass.
template <class data_T, class res_T, typename CONFIG_T>
void layernorm_core(const data_T x[CONFIG_T::seq_len * CONFIG_T::n_in], res_T y[CONFIG_T::seq_len * CONFIG_T::n_in],
                    const typename CONFIG_T::scale_t scale[CONFIG_T::n_in],
                    const typename CONFIG_T::bias_t bias[CONFIG_T::n_in],
                    typename CONFIG_T::xhat_t xh[CONFIG_T::seq_len * CONFIG_T::n_in],
                    typename CONFIG_T::inv_t r[CONFIG_T::seq_len]) {
    constexpr unsigned T = CONFIG_T::seq_len, D = CONFIG_T::n_in;
    using accum_t = typename CONFIG_T::accum_t;
    // 1/D: exact for a power of two (the transformers here have D = 16)
    const ap_ufixed<40, 1> inv_D = 1.0 / (double)D;
    const accum_t eps = CONFIG_T::epsilon;

    // x - mu, the accum_t value, held in a narrower type when that is exact by construction: when accum_t has
    // more integer bits than |x - mu| < 2^I_x can use, nothing saturates, and when D = 2^L, mu = sum / D has only
    // L more fractional bits than x. Same values, narrower multipliers for (x - mu)^2 and xh.
    constexpr int L = (D & (D - 1)) == 0 ? ln_log2(D) : 64;
    constexpr int F_ACC = accum_t::width - accum_t::iwidth;
    constexpr int F_X = data_T::width - data_T::iwidth;
    constexpr bool NO_SAT = data_T::iwidth + 1 < accum_t::iwidth;
    constexpr int F_C = (NO_SAT && F_X + L < F_ACC) ? F_X + L : F_ACC;
    constexpr int I_C = NO_SAT ? data_T::iwidth + 1 : accum_t::iwidth;
    typedef ap_fixed<I_C + F_C, I_C> c_t;

    c_t c[T * D]; // x - mu
    accum_t mu[T], var[T];

LN_MEAN_T:
    for (unsigned t = 0; t < T; t++) {
        accum_t s = 0;
    LN_MEAN:
        for (unsigned i = 0; i < D; i++) {
#pragma HLS PIPELINE II = 1
            s += (accum_t)x[t * D + i];
        }
        mu[t] = (accum_t)(s * inv_D);
    }
LN_VAR_T:
    for (unsigned t = 0; t < T; t++) {
        accum_t q = 0;
    LN_VAR:
        for (unsigned i = 0; i < D; i++) {
#pragma HLS PIPELINE II = 1
            const c_t ci = (accum_t)((accum_t)x[t * D + i] - mu[t]); // exact
            c[t * D + i] = ci;
            q += (accum_t)(ci * ci);
        }
        var[t] = (accum_t)(q * inv_D);
    }
LN_INV:
    for (unsigned t = 0; t < T; t++) {
#pragma HLS PIPELINE off
        r[t] = ln_inv_sqrt<CONFIG_T>((accum_t)(var[t] + eps));
    }
LN_OUT_T:
    for (unsigned t = 0; t < T; t++) {
    LN_OUT:
        for (unsigned i = 0; i < D; i++) {
#pragma HLS PIPELINE II = 1
            const typename CONFIG_T::xhat_t h = (typename CONFIG_T::xhat_t)(c[t * D + i] * r[t]);
            xh[t * D + i] = h;
            y[t * D + i] = (res_T)(scale[i] * h + bias[i]);
        }
    }
}

template <class data_T, class res_T, typename CONFIG_T>
void layernormalization(const data_T x[CONFIG_T::seq_len * CONFIG_T::n_in], res_T y[CONFIG_T::seq_len * CONFIG_T::n_in],
                        const typename CONFIG_T::scale_t scale[CONFIG_T::n_in],
                        const typename CONFIG_T::bias_t bias[CONFIG_T::n_in]) {
    typename CONFIG_T::xhat_t xh[CONFIG_T::seq_len * CONFIG_T::n_in];
    typename CONFIG_T::inv_t r[CONFIG_T::seq_len];
    layernorm_core<data_T, res_T, CONFIG_T>(x, y, scale, bias, xh, r);
}

// io_stream: the same kernel behind a stream interface. A token's statistics need all of its features and the tokens come
// in packets of any size, so the tensor is buffered whole (a functional io_stream interface: upstream has no stream
// LayerNorm either).
template <class data_T, class res_T, typename CONFIG_T>
void layernormalization(hls::stream<data_T> &data, hls::stream<res_T> &res,
                        const typename CONFIG_T::scale_t scale[CONFIG_T::n_in],
                        const typename CONFIG_T::bias_t bias[CONFIG_T::n_in]) {
    typename data_T::value_type x[CONFIG_T::seq_len * CONFIG_T::n_in];
    typename res_T::value_type y[CONFIG_T::seq_len * CONFIG_T::n_in];
    autograd::stream_to_array<CONFIG_T::seq_len * CONFIG_T::n_in>(data, x);
    layernormalization<typename data_T::value_type, typename res_T::value_type, CONFIG_T>(x, y, scale, bias);
    autograd::array_to_stream<CONFIG_T::seq_len * CONFIG_T::n_in>(y, res);
}

} // namespace nnet

#endif
