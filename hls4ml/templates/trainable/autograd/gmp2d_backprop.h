#ifndef AUTOGRAD_GMP2D_BACKPROP_H_
#define AUTOGRAD_GMP2D_BACKPROP_H_

// Backward pass of GlobalMaxPooling2D, io_parallel, channels-last: the gradient of a channel goes to the positions of the
// input that hold its maximum, found again in the saved input of the forward pass. When several positions tie, they share it
// equally, as Keras' GlobalMaxPooling2D (a reduce_max) does:
//
//   dL/dx[ih][iw][c] = (x[ih][iw][c] == max_p x[p][c]) ? g[c] / (number of positions that tie) : 0
//
// A pooling layer has no parameters: nothing is accumulated or updated. CONFIG_T names in_height, in_width, n_filt and the
// types grad_t, in_grad_t and grad_accum_t (the share is formed there: one rounding when the number of ties is not a power
// of two, none otherwise).

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T, class DATA_T>
void gmp2d_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_filt],
                    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt],
                    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int pixels = CONFIG_T::in_height * CONFIG_T::in_width;
    for (int c = 0; c < (int)CONFIG_T::n_filt; c++) {
        DATA_T best = data_in[c];
        for (int p = 1; p < pixels; p++) {
            if (data_in[p * (int)CONFIG_T::n_filt + c] > best) {
                best = data_in[p * (int)CONFIG_T::n_filt + c];
            }
        }
        int ties = 0;
        for (int p = 0; p < pixels; p++) {
            ties += (data_in[p * (int)CONFIG_T::n_filt + c] == best) ? 1 : 0;
        }
        const acc_t share = acc_t(acc_t(grads_in[c]) / acc_t(ties));
        for (int p = 0; p < pixels; p++) {
            const bool is_max = data_in[p * (int)CONFIG_T::n_filt + c] == best;
            grads_out[p * (int)CONFIG_T::n_filt + c] = is_max ? IN_GRAD_T(share) : IN_GRAD_T(0);
        }
    }
}

} // namespace nnet

#endif
