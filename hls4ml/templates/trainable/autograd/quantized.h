#ifndef AUTOGRAD_QUANTIZED_H_
#define AUTOGRAD_QUANTIZED_H_

#include "autograd/scaled.h"
#include "autograd/types.h"
#include <ap_fixed.h>
#include <cmath>
#include <type_traits>

// Straight-through training of a quantized parameter array. The update rule works on a hidden copy of higher precision;
// after the rule, every element of the copy is held inside the range of the hidden format (and the updates that left it are
// counted), and the array that the forward and backward passes read is the layer's quantizer applied to the copy.
//
// Q describes one array (the writer generates one per array):
//   stored_t                      the type of the copy: the hidden format with one integer bit more, so that leaving the
//                                 range is seen; rounds to the nearest value, ties to even, and saturates
//   quantize<T>(h, k)             the quantizer: the value of element k of the visible array for the hidden value h
//   hidden(), saturations()       the copy and its counter
//   lowest(), highest()           the range of the hidden format
//   size                          the number of elements
//   masked, pass(h, k)            optional: the gradient of element k is zero where pass(h, k) is false (HGQ2's kernel
//                                 quantizer saturates and has no gradient outside its range)
//   scaled, refresh(h), scale_of(k)   optional, for a quantizer with a scale (scaled.h): the copy holds the full-precision
//                                 weights, the array the levels. The gradient the rule sees is divided by the scale of the
//                                 channel of the element (the layer after the array multiplies by it), and after the rule
//                                 refresh computes the scales and the levels from the copy (quantize(h, k) is the level of
//                                 element k) and writes the scale array of the layer that holds it

namespace autograd {

template <class Q, class = void> struct masked_of {
    static const bool value = false;
};
template <class Q> struct masked_of<Q, typename make_void<decltype(Q::masked)>::type> {
    static const bool value = Q::masked;
};

template <class Q, class = void> struct scaled_of {
    static const bool value = false;
};
template <class Q> struct scaled_of<Q, typename make_void<decltype(Q::scaled)>::type> {
    static const bool value = Q::scaled;
};

template <class Q> struct HiddenCopy {
    template <class T> static typename Q::stored_t *target(T *) { return Q::hidden(); }

    // the gradient the rule sees: the one given, with the elements the quantizer has no gradient for set to zero ...
    template <class G> static const G *masked_gradient(const G *grad, std::true_type) {
        static G passed[Q::size];
        const typename Q::stored_t *hidden = Q::hidden();
        for (int k = 0; k < Q::size; k++) {
            passed[k] = Q::pass(hidden[k], k) ? grad[k] : G(0);
        }
        return passed;
    }
    template <class G> static const G *masked_gradient(const G *grad, std::false_type) { return grad; }

    // ... and, for a quantizer with a scale, divided by the scale of the channel of the element: the layer that follows the
    // array multiplies by it, so the gradient of the levels is the scale times the gradient of the full-precision weight
    template <class G> static const G *scaled_gradient(const G *grad, std::true_type) {
        static G divided[Q::size];
        for (int k = 0; k < Q::size; k++) {
            divided[k] = G((double)grad[k] / Q::scale_of(k));
        }
        return divided;
    }
    template <class G> static const G *scaled_gradient(const G *grad, std::false_type) { return grad; }

    template <class G> static const G *gradient(const G *grad) {
        return scaled_gradient(masked_gradient(grad, std::integral_constant<bool, masked_of<Q>::value>()),
                               std::integral_constant<bool, scaled_of<Q>::value>());
    }

    // a quantizer with a scale computes the scales and the levels from the copy (and counts a scale that was clipped)
    static void refresh(std::false_type) {}
    static void refresh(std::true_type) { Q::saturations() += Q::refresh(Q::hidden()); }

    // after the rule: saturate and count, then refresh the visible array
    template <class T> static void finish(T *visible, int n) {
        typedef typename Q::stored_t stored_t;
        stored_t *hidden = Q::hidden();
        const stored_t lowest = Q::lowest();
        const stored_t highest = Q::highest();
        for (int k = 0; k < n; k++) {
            if (hidden[k] > highest) {
                hidden[k] = highest;
                Q::saturations()++;
            } else if (hidden[k] < lowest) {
                hidden[k] = lowest;
                Q::saturations()++;
            }
        }
        refresh(std::integral_constant<bool, scaled_of<Q>::value>());
        for (int k = 0; k < n; k++) {
            visible[k] = Q::template quantize<T>(hidden[k], k);
        }
    }
};

} // namespace autograd

#endif
