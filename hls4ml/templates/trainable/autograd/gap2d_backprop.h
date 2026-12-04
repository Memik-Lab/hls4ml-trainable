#ifndef AUTOGRAD_GAP2D_BACKPROP_H_
#define AUTOGRAD_GAP2D_BACKPROP_H_

// Backward pass of GlobalAveragePooling2D, io_parallel, channels-last: every pixel of a channel receives the gradient of
// that channel divided by the number of pixels,
//
//   dL/dx[ih][iw][c] = g[c] / (in_height in_width)
//
// (the same flat gradient with or without keepdims). Nothing is saved from the forward pass and nothing is updated. CONFIG_T
// names in_height, in_width, n_filt and the types grad_t, in_grad_t and grad_accum_t. The division is one rounding in
// grad_accum_t (none when the number of pixels is a power of two); the result is converted to in_grad_t.

#include "autograd/divisor.h"
#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T>
void gap2d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_filt],
                    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename autograd::divisor_of<acc_t, CONFIG_T::in_height * CONFIG_T::in_width>::type divisor_t;
    const int pixels = CONFIG_T::in_height * CONFIG_T::in_width;
    for (int c = 0; c < (int)CONFIG_T::n_filt; c++) {
        const acc_t share = acc_t(acc_t(grads_in[c]) / divisor_t(pixels));
        for (int p = 0; p < pixels; p++) {
            grads_out[p * (int)CONFIG_T::n_filt + c] = IN_GRAD_T(share);
        }
    }
}

} // namespace nnet

#endif
