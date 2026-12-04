#ifndef NNET_NARROW_H_
#define NNET_NARROW_H_

// Exact narrowing of up-cast operands, and the multiply-accumulate fold, of the forward and backward kernels that keep their
// values for the backward pass.
//
// The backward kernels multiply forward values (activations, weights, probabilities: 12 to 23 fractional bits) cast up to
// the gradient product type (for example ap_fixed<37,9>) by gradients of that type. (G)x has G's width, but at most x's own
// fractional bits of it can be non-zero, so a 37 x 37-bit multiplier (about 5 DSPs) computes what a 21 x 37-bit one (2)
// would. narrow_cast<G>(x) is the value (G)x itself -- G's integer bits, rounding and saturation are applied first -- held
// in a type with G's integer bits and only min(x's, G's) fractional bits. Holding it there is exact, so every product, sum
// and rounding that follows is the same number as with (G)x.

#include "ap_fixed.h"

// Multiply-accumulate fold of the sequence kernels: their widest sum-of-products loops form 1/TRAINABLE_MAC_FOLD of the
// products per cycle and take TRAINABLE_MAC_FOLD cycles (or passes) per output, each sum still adding its terms in the order of
// the plain formula. Most of a multiply-accumulate unit's LUTs are the rounding and saturation of its product and of its
// sum, so the fold divides them. A loop over n products uses mac_fold(n): TRAINABLE_MAC_FOLD when it divides n, else 2 or 1.
#ifndef TRAINABLE_MAC_FOLD
#define TRAINABLE_MAC_FOLD 4
#endif

namespace nnet {

constexpr int mac_fold(int n) { return (n % TRAINABLE_MAC_FOLD == 0) ? TRAINABLE_MAC_FOLD : ((n % 2 == 0) ? 2 : 1); }
constexpr int mac_fold2(int a, int b) { return mac_fold(a) < mac_fold(b) ? mac_fold(a) : mac_fold(b); }

template <typename T> struct frac_bits_of {
    static const int value = T::width - T::iwidth;
};

// Type of (G)x for an x with at most SRC_FRAC fractional bits (G a signed ap_fixed).
template <typename G, int SRC_FRAC> struct exact_narrow {
    static const int GF = G::width - G::iwidth;
    static const int NF = SRC_FRAC < GF ? SRC_FRAC : GF;
    typedef ap_fixed<G::iwidth + NF, G::iwidth, AP_TRN, AP_WRAP> type;
};

template <typename G, typename F> struct narrow_of {
    typedef typename exact_narrow<G, frac_bits_of<F>::value>::type type;
};

// (G)x, in narrow_of<G, F>::type
template <typename G, typename F> inline typename narrow_of<G, F>::type narrow_cast(const F &x) {
#pragma HLS INLINE
    return (typename narrow_of<G, F>::type)(G)x;
}

} // namespace nnet

#endif
