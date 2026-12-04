#ifndef AUTOGRAD_CONCATENATE_BACKPROP_H_
#define AUTOGRAD_CONCATENATE_BACKPROP_H_

// Backward pass of Concatenate (two inputs, any axis), io_parallel: the gradient of the output is cut into the pieces the
// inputs filled. With the shapes of the inputs split at the axis into outer (the product of the dimensions before it),
// their lengths along it (cat_a, cat_b) and inner (the product of the dimensions after it), the output is, for every
// outer index, the block of the first input (cat_a inner elements) and then that of the second (cat_b inner elements), so
//
//   dL/da[o][t] = g[o][t]                 for t < cat_a inner
//   dL/db[o][t] = g[o][cat_a inner + t]   for t < cat_b inner
//
// Nothing is saved from the forward pass. The values are converted to the type of the gradient of the input they go to. An
// input that needs no gradient is passed as (char *)0. CONFIG_T names cat_outer, cat_inner, cat_a, cat_b (the members the
// training config adds) and grad_t.

#include <ap_fixed.h>

namespace nnet {

namespace concatenate_backprop_detail {

// the piece of one input: `length` elements (cat_x inner) of each outer block, starting `offset` elements into it
template <class CONFIG_T, class OUT_T, int LENGTH, int OFFSET> struct Piece {
    static void run(OUT_T *out, const typename CONFIG_T::grad_t *gradient) {
        const int block = (CONFIG_T::cat_a + CONFIG_T::cat_b) * CONFIG_T::cat_inner;
        for (int o = 0; o < (int)CONFIG_T::cat_outer; o++) {
            for (int t = 0; t < LENGTH; t++) {
                out[o * LENGTH + t] = OUT_T(gradient[o * block + OFFSET + t]);
            }
        }
    }
};

// the input needs no gradient: it is passed as (char *)0
template <class CONFIG_T, int LENGTH, int OFFSET> struct Piece<CONFIG_T, char, LENGTH, OFFSET> {
    static void run(char *, const typename CONFIG_T::grad_t *) {}
};

} // namespace concatenate_backprop_detail

template <class CONFIG_T, class OUT0, class OUT1>
void concatenate_backpass(const typename CONFIG_T::grad_t
                              grads_in[CONFIG_T::cat_outer * (CONFIG_T::cat_a + CONFIG_T::cat_b) * CONFIG_T::cat_inner],
                          OUT0 grads_out0[CONFIG_T::cat_outer * CONFIG_T::cat_a * CONFIG_T::cat_inner],
                          OUT1 grads_out1[CONFIG_T::cat_outer * CONFIG_T::cat_b * CONFIG_T::cat_inner]) {
    using namespace concatenate_backprop_detail;
    Piece<CONFIG_T, OUT0, CONFIG_T::cat_a * CONFIG_T::cat_inner, 0>::run(grads_out0, grads_in);
    Piece<CONFIG_T, OUT1, CONFIG_T::cat_b * CONFIG_T::cat_inner, CONFIG_T::cat_a * CONFIG_T::cat_inner>::run(grads_out1,
                                                                                                             grads_in);
}

} // namespace nnet

#endif
