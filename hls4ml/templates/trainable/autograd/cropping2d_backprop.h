#ifndef AUTOGRAD_CROPPING2D_BACKPROP_H_
#define AUTOGRAD_CROPPING2D_BACKPROP_H_

// Backward pass of Cropping2D, io_parallel, channels-last: the dual of ZeroPadding2D. The cropped border did not reach the
// output, so it gets no gradient; the rest of the gradient is copied back to the pixel it came from,
//
//   dL/dx[ih][iw][c] = g[ih - crop_top][iw - crop_left][c]  inside the window that was kept, 0 outside it
//
// Nothing is saved from the forward pass and nothing is updated. CONFIG_T names in_height, in_width, out_height, out_width,
// n_chan, crop_top, crop_left and the types grad_t and in_grad_t.

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T>
void cropping2d_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan],
    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan]) {
    for (int ih = 0; ih < (int)CONFIG_T::in_height; ih++) {
        for (int iw = 0; iw < (int)CONFIG_T::in_width; iw++) {
            const int oh = ih - (int)CONFIG_T::crop_top;
            const int ow = iw - (int)CONFIG_T::crop_left;
            const bool kept = oh >= 0 && oh < (int)CONFIG_T::out_height && ow >= 0 && ow < (int)CONFIG_T::out_width;
            for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
                grads_out[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c] =
                    kept ? IN_GRAD_T(grads_in[(oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_chan + c])
                         : IN_GRAD_T(0);
            }
        }
    }
}

} // namespace nnet

#endif
