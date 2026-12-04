#ifndef AUTOGRAD_HARD_ACTIVATION_BACKPROP_H_
#define AUTOGRAD_HARD_ACTIVATION_BACKPROP_H_

// Backward pass of hard sigmoid and hard tanh, io_parallel. hls4ml's forward computes s = clip(slope x + shift, 0, 1) (the
// hard sigmoid) and 2 s - 1 (the hard tanh), so the gradient is the slope (twice it for the hard tanh) where the line is
// strictly inside the clip and zero where it is clipped; a value at the limit counts as clipped, as in the rest of the
// training:
//
//   dL/dx[i] = (0 < slope x[i] + shift < 1) ? factor slope g[i] : 0
//
// The line is formed as the forward forms it (CONFIG_T::slope * x + CONFIG_T::shift), from the pre-activation saved by the
// top function. CONFIG_T is hls4ml's hard activation config (n_in, slope, shift) plus the types grad_t, grad_accum_t (the
// product is formed there) and in_grad_t (of dL/dx; the layer below).

#include <ap_fixed.h>

namespace nnet {

template <int FACTOR, class CONFIG_T, class DATA_T>
void hard_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                   typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::in_grad_t out_t;
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        auto line = CONFIG_T::slope * pre_activation[i] + CONFIG_T::shift;
        grads_out[i] =
            (line > 0 && line < 1) ? out_t(acc_t(grads_in[i]) * acc_t(FACTOR * acc_t(CONFIG_T::slope))) : out_t(0);
    }
}

template <class CONFIG_T, class DATA_T>
void hard_sigmoid_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                           typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in],
                           const DATA_T pre_activation[CONFIG_T::n_in]) {
    hard_backpass<1, CONFIG_T>(grads_in, grads_out, pre_activation);
}

template <class CONFIG_T, class DATA_T>
void hard_tanh_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                        typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in],
                        const DATA_T pre_activation[CONFIG_T::n_in]) {
    hard_backpass<2, CONFIG_T>(grads_in, grads_out, pre_activation);
}

} // namespace nnet

#endif
