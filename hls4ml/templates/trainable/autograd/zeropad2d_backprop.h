#ifndef AUTOGRAD_ZEROPAD2D_BACKPROP_H_
#define AUTOGRAD_ZEROPAD2D_BACKPROP_H_

// Backward pass of ZeroPadding2D, io_parallel, channels-last: the padded border carries no gradient to the input, the rest
// of the gradient is copied to the pixel it came from,
//
//   dL/dx[ih][iw][c] = g[ih + pad_top][iw + pad_left][c]
//
// Nothing is saved from the forward pass and nothing is updated. CONFIG_T names in_height, in_width, n_chan, out_width,
// pad_top, pad_left and the types grad_t and in_grad_t.

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T>
void zeropad2d_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan],
    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan]) {
    for (int ih = 0; ih < (int)CONFIG_T::in_height; ih++) {
        for (int iw = 0; iw < (int)CONFIG_T::in_width; iw++) {
            for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
                const int source =
                    ((ih + (int)CONFIG_T::pad_top) * (int)CONFIG_T::out_width + iw + (int)CONFIG_T::pad_left) *
                        (int)CONFIG_T::n_chan +
                    c;
                grads_out[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c] = IN_GRAD_T(grads_in[source]);
            }
        }
    }
}

} // namespace nnet

#endif
