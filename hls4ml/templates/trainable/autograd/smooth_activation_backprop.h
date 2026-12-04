#ifndef AUTOGRAD_SMOOTH_ACTIVATION_BACKPROP_H_
#define AUTOGRAD_SMOOTH_ACTIVATION_BACKPROP_H_

// Backward pass of GELU and swish (SiLU), io_parallel: the gradient is multiplied by the derivative of the activation at the
// pre-activation (the input of the layer in the forward pass of this sample, saved by the top function),
//
//   dL/dx[i] = g[i] f'(x[i])
//
// with f' read from a table over the range of the forward table (nnet_utils/nnet_activation_extra.h): the same bins, the
// value of a bin being the derivative at its centre; above the range f' is 1, below it 0. CONFIG_T names n_in, table_size
// and table_t (the layer's activation config) and the types grad_t (of g) and in_grad_t (of dL/dx; the layer below).

#include <ap_fixed.h>

#include "nnet_utils/nnet_activation_extra.h"

namespace nnet {

template <class FUNCTION, class CONFIG_T, class DATA_T>
void smooth_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                     typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::in_grad_t out_t;
#ifdef __HLS_SYN__
    bool initialized = false;
    typename CONFIG_T::table_t table[CONFIG_T::table_size];
#else
    static bool initialized = false;
    static typename CONFIG_T::table_t table[CONFIG_T::table_size];
#endif
    if (!initialized) {
        extra_activation::init_table<FUNCTION, true, CONFIG_T>(table);
        initialized = true;
    }
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        const typename CONFIG_T::table_t slope =
            extra_activation::lookup<FUNCTION, true, CONFIG_T>(pre_activation[i], table);
        grads_out[i] = out_t(grads_in[i] * slope);
    }
}

template <class CONFIG_T, class DATA_T>
void gelu_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                   typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in]) {
    smooth_backpass<extra_activation::Gelu, CONFIG_T>(grads_in, grads_out, pre_activation);
}

template <class CONFIG_T, class DATA_T>
void silu_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                   typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in]) {
    smooth_backpass<extra_activation::Silu, CONFIG_T>(grads_in, grads_out, pre_activation);
}

} // namespace nnet

#endif
