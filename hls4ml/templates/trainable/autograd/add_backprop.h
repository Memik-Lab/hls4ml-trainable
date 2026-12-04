#ifndef AUTOGRAD_ADD_BACKPROP_H_
#define AUTOGRAD_ADD_BACKPROP_H_

// Backward pass of Add (two inputs), io_parallel: the gradient of the sum goes unchanged to each input, converted to the
// type of the input's own gradient. A tensor that feeds several layers (the skip of a residual block) receives one gradient
// from each; the walk sums them (top.py). An input that needs no gradient is passed as (char *)0. CONFIG_T names n_elem and
// grad_t.

#include <ap_fixed.h>

namespace nnet {

namespace add_backprop_detail {

template <class CONFIG_T, class OUT_T> struct Store {
    static void run(OUT_T *out, const typename CONFIG_T::grad_t *gradient) {
        for (int k = 0; k < (int)CONFIG_T::n_elem; k++) {
            out[k] = OUT_T(gradient[k]);
        }
    }
};

// the input needs no gradient: it is passed as (char *)0
template <class CONFIG_T> struct Store<CONFIG_T, char> {
    static void run(char *, const typename CONFIG_T::grad_t *) {}
};

} // namespace add_backprop_detail

template <class CONFIG_T, class OUT0, class OUT1>
void add_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_elem], OUT0 grads_out0[CONFIG_T::n_elem],
                  OUT1 grads_out1[CONFIG_T::n_elem]) {
    add_backprop_detail::Store<CONFIG_T, OUT0>::run(grads_out0, grads_in);
    add_backprop_detail::Store<CONFIG_T, OUT1>::run(grads_out1, grads_in);
}

} // namespace nnet

#endif
