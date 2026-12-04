#ifndef FXP_EXP_H_
#define FXP_EXP_H_

// e^-a, the sigmoid and the tail of the softplus for the loss of binary cross-entropy of logits, exact to the quantum of the
// type they are held in (autograd::fxp_exp of fxp_utils.h is (1 + x/32)^32: good to about 1e-2). The work is done in a type
// of 32 integer and 48 fractional bits whatever the type of the argument is.
//
//   e^-a (a >= 0):  a = n ln 2 + r, 0 <= r < ln 2;  e^-a = 2^-n e^-r;  e^-r = 1 - r (1 - r/2 (1 - r/3 (...))), 13 terms,
//                   the truncation error is below 1e-12; above n = 60 the result is 0 (below any type's quantum)
//   sigmoid(z):     1 / (1 + e^-z) for z >= 0 and e^z / (1 + e^z) for z < 0: the divisor is between 1 and 2
//   softplus tail:  ln(1 + e^-a) = fxp_ln(1 + e^-a), which is the term that completes max(z, 0) - z y into the loss

#include "autograd/fxp_log.h"
#include <ap_fixed.h>

namespace autograd {

typedef ap_fixed<80, 32, AP_RND, AP_SAT> fxp_exp_wide_t;

inline fxp_exp_wide_t fxp_exp_neg_wide(fxp_exp_wide_t a) {
#pragma HLS INLINE
    typedef fxp_exp_wide_t W;
    if (a <= (W)0)
        return W(1);
    const W ln2 = W(0.6931471805599453);
    const W log2e = W(1.4426950408889634);
    const int n = (int)(a * log2e); // truncation of a positive number: the floor
    if (n > 60)
        return W(0);
    const W r = W(a - W(n) * ln2);
    W t = W(1);
    for (int k = 13; k >= 1; --k) {
        t = W(W(1) - W(r * t) * W(1.0 / k));
    }
    return W(t >> n);
}

// e^-a for a >= 0 (a value below 0 gives 1)
template <typename T> inline T fxp_exp_neg(T a) {
#pragma HLS INLINE
    return (T)fxp_exp_neg_wide((fxp_exp_wide_t)a);
}

template <typename T> inline T fxp_sigmoid(T z) {
#pragma HLS INLINE
    typedef fxp_exp_wide_t W;
    const W v = (W)z;
    const W e = fxp_exp_neg_wide(v < 0 ? W(-v) : v);
    return (T)(v < 0 ? W(e / (W(1) + e)) : W(W(1) / (W(1) + e)));
}

// ln(1 + e^-a) for a >= 0
template <typename T> inline T fxp_softplus_tail(T a) {
#pragma HLS INLINE
    typedef fxp_exp_wide_t W;
    return (T)fxp_ln(W(W(1) + fxp_exp_neg_wide((W)a)));
}

} // namespace autograd

#endif // FXP_EXP_H_
