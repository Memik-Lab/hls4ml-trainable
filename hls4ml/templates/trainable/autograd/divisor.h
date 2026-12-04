#ifndef AUTOGRAD_DIVISOR_H_
#define AUTOGRAD_DIVISOR_H_

// A count as the divisor of a value held in the accumulator type ACC_T. Converted into ACC_T itself, a count that needs more
// integer bits than ACC_T has saturates or wraps (9 in a type of 3 integer bits becomes 3.99 or 1, 5 becomes -3) and the
// quotient is wrong. The divisor type has ACC_T's fraction bits and the integer bits (sign included) that hold N, the
// largest count, or ACC_T's own if they are more: the quotient type of ap_fixed depends on the fraction bits of the
// divisor only, so where ACC_T held the count the result is the same as before.

#include <ap_fixed.h>

namespace autograd {

constexpr int bits_to_hold(unsigned n) { return n == 0 ? 1 : 1 + bits_to_hold(n >> 1); }

template <class ACC_T, unsigned N> struct divisor_of {
    static const int integer = (ACC_T::iwidth > bits_to_hold(N) + 1) ? ACC_T::iwidth : bits_to_hold(N) + 1;
    typedef ap_fixed<integer + (ACC_T::width - ACC_T::iwidth), integer> type;
};

} // namespace autograd

#endif
