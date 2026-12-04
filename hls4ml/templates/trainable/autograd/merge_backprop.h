#ifndef AUTOGRAD_MERGE_BACKPROP_H_
#define AUTOGRAD_MERGE_BACKPROP_H_

// Backward pass of the merge layers with two inputs of the same size other than Add and Concatenate, io_parallel. For the
// gradient g of the output, element by element:
//
//   Subtract   y = a - b     dL/da = g        dL/db = -g
//   Multiply   y = a b       dL/da = g b      dL/db = g a
//   Average    y = (a + b)/2 dL/da = g / 2    dL/db = g / 2
//   Dot        y = sum a b   dL/da = g b      dL/db = g a        (g is one value: the output has one element)
//   Maximum    y = max(a, b) the whole gradient goes to the input that was larger, to the first one on a tie (a >= b);
//   Minimum    y = min(a, b) to the input that was smaller, to the first one on a tie (a <= b): the rule of Keras and
//   TensorFlow
//
// Each product and each half is formed exactly (ap_fixed products are full precision) and converted once, into the type of
// the gradient of the input it goes to. A tensor that feeds several layers receives one gradient from each; the walk sums
// them (top.py). An input that needs no gradient is passed as (char *)0. Multiply, Dot, Maximum and Minimum read the two
// inputs of the forward pass of this sample (saved by the top function). CONFIG_T names n_elem (n_in for Dot) and grad_t.

#include <ap_fixed.h>

namespace nnet {

namespace merge_backprop_detail {

// Maximum and Minimum: the gradient of element k goes to the first input where it was chosen, or tied (a >= b for the
// maximum, a <= b for the minimum), to the second where the other one was; the input not chosen gets an exact zero
template <bool MAXIMUM, class CONFIG_T, bool FIRST, class OUT_T> struct Choose {
    template <class D0, class D1>
    static void run(OUT_T *out, const typename CONFIG_T::grad_t *gradient, const D0 *a, const D1 *b) {
        for (int k = 0; k < (int)CONFIG_T::n_elem; k++) {
            const bool first_chosen = MAXIMUM ? !(a[k] < b[k]) : !(a[k] > b[k]);
            out[k] = (first_chosen == FIRST) ? OUT_T(gradient[k]) : OUT_T(0);
        }
    }
};

template <bool MAXIMUM, class CONFIG_T, bool FIRST> struct Choose<MAXIMUM, CONFIG_T, FIRST, char> {
    template <class D0, class D1> static void run(char *, const typename CONFIG_T::grad_t *, const D0 *, const D1 *) {}
};

// the saved input that a merge that does not read the forward values is given: nothing to read
struct Unused {};
template <class D> inline const D &at(const D *values, int k) { return values[k]; }
inline Unused at(const Unused *, int) { return Unused(); }

// which gradient of the output, and of what, is stored for an input: a Store per kind of merge
struct SubtractFirst {
    template <class G, class D> static auto term(const G &g, const D &) -> G { return g; }
};
struct SubtractSecond {
    template <class G, class D> static auto term(const G &g, const D &) -> decltype(-g) { return -g; }
};
struct Product {
    template <class G, class D> static auto term(const G &g, const D &other) -> decltype(g * other) { return g * other; }
};
struct Half {
    template <class G, class D> static auto term(const G &g, const D &) -> decltype(g * ap_ufixed<2, 0>(0.5)) {
        return g * ap_ufixed<2, 0>(0.5);
    }
};

// the term of element k, as the elements of the gradient (one per element) or the one of a Dot
template <int N, bool SCALAR> struct Index {
    static int of(int k) { return k; }
};
template <int N> struct Index<N, true> {
    static int of(int) { return 0; }
};

template <class CONFIG_T, class TERM, int N, bool SCALAR, class OUT_T> struct Store {
    template <class D> static void run(OUT_T *out, const typename CONFIG_T::grad_t *gradient, const D *other) {
        for (int k = 0; k < N; k++) {
            out[k] = OUT_T(TERM::term(gradient[Index<N, SCALAR>::of(k)], at(other, k)));
        }
    }
};

// the input needs no gradient: it is passed as (char *)0
template <class CONFIG_T, class TERM, int N, bool SCALAR> struct Store<CONFIG_T, TERM, N, SCALAR, char> {
    template <class D> static void run(char *, const typename CONFIG_T::grad_t *, const D *) {}
};

} // namespace merge_backprop_detail

template <class CONFIG_T, class OUT0, class OUT1>
void subtract_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_elem], OUT0 grads_out0[CONFIG_T::n_elem],
                       OUT1 grads_out1[CONFIG_T::n_elem]) {
    using namespace merge_backprop_detail;
    const Unused *none = 0;
    Store<CONFIG_T, SubtractFirst, CONFIG_T::n_elem, false, OUT0>::run(grads_out0, grads_in, none);
    Store<CONFIG_T, SubtractSecond, CONFIG_T::n_elem, false, OUT1>::run(grads_out1, grads_in, none);
}

template <class CONFIG_T, class OUT0, class OUT1>
void average_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_elem], OUT0 grads_out0[CONFIG_T::n_elem],
                      OUT1 grads_out1[CONFIG_T::n_elem]) {
    using namespace merge_backprop_detail;
    const Unused *none = 0;
    Store<CONFIG_T, Half, CONFIG_T::n_elem, false, OUT0>::run(grads_out0, grads_in, none);
    Store<CONFIG_T, Half, CONFIG_T::n_elem, false, OUT1>::run(grads_out1, grads_in, none);
}

template <class CONFIG_T, class OUT0, class OUT1, class DATA0, class DATA1>
void multiply_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_elem], OUT0 grads_out0[CONFIG_T::n_elem],
                       OUT1 grads_out1[CONFIG_T::n_elem], const DATA0 first[CONFIG_T::n_elem],
                       const DATA1 second[CONFIG_T::n_elem]) {
    using namespace merge_backprop_detail;
    // the gradient of an input is the gradient times the other input
    Store<CONFIG_T, Product, CONFIG_T::n_elem, false, OUT0>::run(grads_out0, grads_in, second);
    Store<CONFIG_T, Product, CONFIG_T::n_elem, false, OUT1>::run(grads_out1, grads_in, first);
}

template <class CONFIG_T, class OUT0, class OUT1, class DATA0, class DATA1>
void maximum_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_elem], OUT0 grads_out0[CONFIG_T::n_elem],
                      OUT1 grads_out1[CONFIG_T::n_elem], const DATA0 first[CONFIG_T::n_elem],
                      const DATA1 second[CONFIG_T::n_elem]) {
    using namespace merge_backprop_detail;
    Choose<true, CONFIG_T, true, OUT0>::run(grads_out0, grads_in, first, second);
    Choose<true, CONFIG_T, false, OUT1>::run(grads_out1, grads_in, first, second);
}

template <class CONFIG_T, class OUT0, class OUT1, class DATA0, class DATA1>
void minimum_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_elem], OUT0 grads_out0[CONFIG_T::n_elem],
                      OUT1 grads_out1[CONFIG_T::n_elem], const DATA0 first[CONFIG_T::n_elem],
                      const DATA1 second[CONFIG_T::n_elem]) {
    using namespace merge_backprop_detail;
    Choose<false, CONFIG_T, true, OUT0>::run(grads_out0, grads_in, first, second);
    Choose<false, CONFIG_T, false, OUT1>::run(grads_out1, grads_in, first, second);
}

template <class CONFIG_T, class OUT0, class OUT1, class DATA0, class DATA1>
void dot1d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_out], OUT0 grads_out0[CONFIG_T::n_in],
                    OUT1 grads_out1[CONFIG_T::n_in], const DATA0 first[CONFIG_T::n_in], const DATA1 second[CONFIG_T::n_in]) {
    using namespace merge_backprop_detail;
    Store<CONFIG_T, Product, CONFIG_T::n_in, true, OUT0>::run(grads_out0, grads_in, second);
    Store<CONFIG_T, Product, CONFIG_T::n_in, true, OUT1>::run(grads_out1, grads_in, first);
}

} // namespace nnet

#endif
