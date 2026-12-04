// Fixed-point helpers of the training kernels.
#ifndef FXP_UTILS_H_
#define FXP_UTILS_H_

#include <ap_fixed.h>
#include <ap_int.h>
#ifdef __SYNTHESIS__
#include "hls_math.h" // hls::sqrt; <cmath> is not available to synthesis
#else
#include <cmath>
#endif

namespace autograd {
// Rounded right-shift (nearest, ties away from zero) with saturation for ap_fixed.
//
// Rounding adds HALF OF THE POST-SHIFT LSB (raw bit s-1) to the magnitude before truncating.
// It used to add 2^-(s+1) in the REAL domain, regardless of the fractional width, which
// returned x/2^s +- 2^-(2s+1): +-0.125 for s=1, +-0.03125 for s=2. In the dense kappa_col
// guard that offset exceeded the gradients being scaled (jet-tagging GRU: median |dL/dh|
// 0.089 became 0.152) and capped on-chip accuracy; every batch average (s = B_log2) carried
// a +-2^-(2*B_log2+1) offset too. Rounding the magnitude keeps negatives symmetric, since
// the arithmetic shift floors.
template <int TW, int TI, ap_q_mode Q, ap_o_mode O>
static inline ap_fixed<TW, TI, Q, O> rshift_round_sat(ap_fixed<TW, TI, Q, O> x, ap_uint<16> s) {
#pragma HLS INLINE
    if (s == 0)
        return x;

    using WIDE = ap_fixed<TW + 2, TI + 2, AP_TRN, AP_SAT>;

    // Huge shift -> zero (let cast saturate to 0)
    if (s >= (TW + 1))
        return (ap_fixed<TW, TI, Q, O>)(WIDE)0;

    WIDE w = (WIDE)x;
    const bool neg = (w < 0);
    WIDE mag = neg ? (WIDE)(-w) : w;

    WIDE half = 0;
    half[(int)s - 1] = 1; // half of the LSB left after shifting by s

    mag = (WIDE)(mag + half);
    mag >>= s;

    return (ap_fixed<TW, TI, Q, O>)(neg ? (WIDE)(-mag) : mag); // saturating cast by O
}

template <int W> static inline ap_int<W> rshift_round_sat(ap_int<W> x, ap_uint<16> s) {
#pragma HLS INLINE
    if (s <= 0)
        return x;
    using WIDE = ap_int<W + 2>;
    WIDE w = (WIDE)x;
    if (s >= W + 1)
        return (x >= 0) ? (ap_int<W>)0 : (ap_int<W>)(-1); // sign
    // Round the magnitude (ties away from zero) and restore the sign. The earlier code subtracted `add` from a negative
    // value and then shifted, which floors: -100 >> 1 gave -51 instead of -50.
    const bool neg = (w < 0);
    WIDE mag = neg ? (WIDE)(-w) : w;
    WIDE add = (WIDE)1 << (s - 1);
    mag = (mag + add) >> s;
    WIDE y = neg ? (WIDE)(-mag) : mag;

    // Saturate to ap_int<W> range manually
    const WIDE minv = (WIDE)(-((WIDE)1 << (W - 1)));
    const WIDE maxv = (WIDE)(((WIDE)1 << (W - 1)) - 1);
    if (y < minv)
        y = minv;
    if (y > maxv)
        y = maxv;
    return (ap_int<W>)y;
}

// fixed-point square root to avoid errors with std::sqrt
// The synthesis branch must call hls::sqrt: std::sqrt does not exist under __SYNTHESIS__
// (`no member named 'sqrt' in namespace 'std'`), which stopped csynth in its front end.
template <typename T> inline T fxp_sqrt(T x) {
#ifdef __SYNTHESIS__
    return hls::sqrt(x); // synthesizable fixed-point sqrt
#else
    return (T)std::sqrt((double)x); // simulation only
#endif
}

// ----- clamp to [0,1] in fixed-point -----
template <typename T> inline T fxp_clip01(T x) {
    T zero = (T)0, one = (T)1;
    if (x < zero)
        x = zero;
    if (x > one)
        x = one;
    return x;
}

// ----- exp(x) via repeated squaring: (1 + x/2^K)^(2^K) -----
template <typename T> inline T fxp_exp(T x) {
    // Works well for x in ~[-8, 0] (typical after max-subtraction).
    // For x > 0 it's still OK but grows error; you can clamp if desired.
    const int K = 5; // tune if you want slightly better accuracy
    // Scale
    T y = (T)1 + (x >> K); // (1 + x/2^K)
// Repeated squaring K times
#pragma HLS INLINE
    for (int i = 0; i < K; ++i) {
#pragma HLS UNROLL
        y = (T)(y * y);
    }
    return y;
}

// ----- ln(x) for x>0 using range reduction to [0.5,1) + log1p series -----
template <typename T> inline T fxp_log_pos(T x) {
    // Guard tiny/invalid
    if (x <= (T)0)
        return (T)0; // or a large negative clamped value

    // Normalize: x = m * 2^k with m in [0.5,1)
    // We do it with multiply/divide by 2, bounded loops (synthesizable).
    const T half = (T)0.5;
    const T one = (T)1.0;
    const T ln2 = (T)0.6931471805599453;

    int k = 0;
    T m = x;
    // Bring m into [0.5, 1)
    // Upper bound loops to (integer bits + a couple) to keep HLS happy.
    // (Your widths are small; 32 iterations is plenty.)
    for (int i = 0; i < 32 && m >= one; ++i) {
        m = (T)(m * half);
        ++k;
    }
    for (int i = 0; i < 32 && m < half; ++i) {
        m = (T)(m + m);
        --k;
    }

    // Now m in [0.5,1). Use log1p(t) with t = m-1 in [-0.5,0).
    T t = (T)(m - one);
    T t2 = (T)(t * t);
    T t3 = (T)(t2 * t);
    // 3-term series: ln(1+t) ≈ t - t^2/2 + t^3/3 (good enough for loss)
    T s = (T)(t - (T)0.5 * t2 + (T)(0.3333333333333333) * t3);

    return (T)(s + (T)k * ln2);
}

// Signed ap_fixed: return |a| with the SAME type/policies as input.
template <int W, int I, ap_q_mode Q, ap_o_mode O, int N>
static inline ap_fixed<W, I, Q, O, N> fxp_abs(ap_fixed<W, I, Q, O, N> a) {
#pragma HLS INLINE
    return (a < 0) ? (ap_fixed<W, I, Q, O, N>)(-a) // cast back to same type to unify the ?: branches
                   : a;
}

// Unsigned ap_ufixed: already nonnegative.
template <int W, int I, ap_q_mode Q, ap_o_mode O, int N>
static inline ap_ufixed<W, I, Q, O, N> fxp_abs(ap_ufixed<W, I, Q, O, N> a) {
#pragma HLS INLINE
    return a;
}

// Fallback for plain C++ numerics (int/float/double)
template <typename T> static inline T fxp_abs(T a) {
#pragma HLS INLINE
    return (a < 0) ? (T)(-a) : a;
}
// Priority-encode MSB. Safe for synthesis. W up to, say, 64–128 is fine.
// You can UNROLL if W is small and you want 1-cycle combinational behavior.
template <int W> static inline int msb_index(ap_uint<W> raw) {
#pragma HLS INLINE
    if (raw == 0)
        return -1;
    int msb = -1;
MSB_SCAN:
    for (int b = W - 1; b >= 0; --b) {
#pragma HLS PIPELINE II = 1
        if (raw[b]) {
            msb = b;
            break;
        }
    }
    return msb;
}

// ceil(log2(x)) for x > 0 as ap_(u)fixed; negative for x < 1; the sentinel -32768 ("minus infinity") for x <= 0,
// so that max(0, m - n) still yields 0.
// Unsigned version for ap_ufixed (preferred if you already have |x|).
template <int WL, int IWL, ap_q_mode Q = AP_TRN, ap_o_mode O = AP_WRAP, int N = 0>
static inline ap_int<16> ceil_log2_ufixed(ap_ufixed<WL, IWL, Q, O, N> x) {
#pragma HLS INLINE
    const ap_int<16> NEG_INF = ap_int<16>(-32768); // sentinel for "−∞"

    if (x <= 0)
        return NEG_INF;

    const int F = WL - IWL; // fractional bits
    ap_uint<WL> raw = x.range(WL - 1, 0);

    // msb_index<WL> should return -1 if raw==0
    const int msb = msb_index<WL>(raw);
    if (msb < 0)
        return ap_int<16>(-32768); // x == 0

    // test power-of-two in fixed representation (includes frac powers like 0.5)
    const ap_uint<WL> raw_minus1 = raw - 1;
    const bool is_pow2 = (raw & raw_minus1) == 0;

    ap_int<16> floor_e = ap_int<16>(msb - F); // floor(log2(x))
    ap_int<16> ceil_e = floor_e;
    if (!is_pow2)
        ceil_e = ap_int<16>(floor_e + ap_int<16>(1)); // explicit cast to keep width stable
    return ceil_e;
}

// Signed version for ap_fixed (takes absolute value then forwards to _ufixed).
// magnitude -> unsigned fixed with same WL/IWL
template <int WL, int IWL, ap_q_mode Q, ap_o_mode O, int N>
static inline ap_int<16> ceil_log2_fixed(ap_fixed<WL, IWL, Q, O, N> x) {
#pragma HLS INLINE
    ap_ufixed<WL, IWL, AP_TRN, AP_WRAP, N> u = ap_ufixed<WL, IWL, AP_TRN, AP_WRAP, N>(autograd::fxp_abs(x));
    return ceil_log2_ufixed(u); // your verified unsigned path
}

// Convenience overloads in case we ever pass a ufixed.
template <int WL, int IWL, ap_q_mode Q, ap_o_mode O, int N>
static inline ap_int<16> ceil_log2_fixed(ap_ufixed<WL, IWL, Q, O, N> x) {
    return ceil_log2_ufixed(x);
}

} // namespace autograd

#endif // FXP_UTILS_H_