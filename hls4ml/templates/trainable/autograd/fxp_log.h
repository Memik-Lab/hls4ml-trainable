#ifndef FXP_LOG_H_
#define FXP_LOG_H_

// The natural logarithm for the losses whose gradient contains one (MSLE, and the loss of KL divergence). autograd::fxp_log_pos
// (fxp_utils.h) is a 3-term series, good to 0.03: enough for the value of a loss that is only reported, not for a gradient.
// fxp_ln is as exact as the type it is held in.
//
//   x = m 2^k with m in [1/sqrt(2), sqrt(2))          ln(x) = k ln(2) + ln(m)
//   ln(m) = 2 atanh(z),  z = (m - 1) / (m + 1),  |z| < 0.172,  five terms: 2 z (1 + z^2/3 + z^4/5 + z^6/7 + z^8/9)
//
// The truncated terms sum to less than 1e-9, so the result is exact to the quantum of T (the final rounding). The work is done
// in a type of 50 fractional bits and 30 integer bits (inputs up to 2^29); the loops that bring m into range have a bound, as
// the synthesis tools need. A value that is not positive gives 0, as fxp_log_pos does (the callers clip before).

#include <ap_fixed.h>

namespace autograd {

template <typename T> inline T fxp_ln(T x) {
#pragma HLS INLINE
    typedef ap_fixed<80, 30, AP_RND, AP_SAT> W;
    if (x <= (T)0)
        return (T)0;

    const W sqrt2 = W(1.4142135623730951);
    const W inv_sqrt2 = W(0.7071067811865476);
    const W one = W(1);
    const W ln2 = W(0.6931471805599453);

    W m = (W)x;
    int k = 0;
    for (int i = 0; i < 40 && m >= sqrt2; ++i) {
        m >>= 1;
        ++k;
    }
    for (int i = 0; i < 40 && m < inv_sqrt2; ++i) {
        m <<= 1;
        --k;
    }

    const W z = (W)((m - one) / (m + one));
    const W z2 = (W)(z * z);
    W t = W(1.0 / 9.0);
    t = (W)(t * z2 + W(1.0 / 7.0));
    t = (W)(t * z2 + W(1.0 / 5.0));
    t = (W)(t * z2 + W(1.0 / 3.0));
    t = (W)(t * z2 + one);
    const W ln_m = (W)(z * t + z * t);
    return (T)(ln_m + (W)k * ln2);
}

} // namespace autograd

#endif // FXP_LOG_H_
