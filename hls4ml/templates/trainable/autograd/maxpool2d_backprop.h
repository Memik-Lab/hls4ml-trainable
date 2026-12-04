#ifndef AUTOGRAD_MAXPOOL2D_BACKPROP_H_
#define AUTOGRAD_MAXPOOL2D_BACKPROP_H_

// Backward pass of MaxPooling2D, io_parallel, channels-last: the gradient of an output pixel goes to the input position that
// holds the maximum of its window, found again in the saved input of the forward pass (the first maximum in row-major window
// order when there is a tie, as Keras does); windows that overlap add their gradients, and taps in the padding are never
// the maximum. A pooling layer has no parameters: nothing is accumulated or updated.
//
//   dL/dx[ih][iw][c] = sum of g[oh][ow][c] over the windows whose arg-max is (ih, iw)
//
// CONFIG_T is the training config struct of the layer: the pooling config (in_height, in_width, n_filt, pool_height,
// pool_width, stride_*, pad_top, pad_left, out_height, out_width) plus grad_t, in_grad_t and grad_accum_t.

#include "autograd/window.h"
#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T, class DATA_T>
void maxpool2d_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt],
    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt],
    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    static acc_t acc[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt];
    for (int k = 0; k < (int)(CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt); k++) {
        acc[k] = 0;
    }
    for (int oh = 0; oh < (int)CONFIG_T::out_height; oh++) {
        for (int ow = 0; ow < (int)CONFIG_T::out_width; ow++) {
            for (int c = 0; c < (int)CONFIG_T::n_filt; c++) {
                int best = -1;
                for (int ph = 0; ph < (int)CONFIG_T::pool_height; ph++) {
                    const int ih =
                        autograd::window_tap(oh, CONFIG_T::stride_height, ph, CONFIG_T::pad_top, CONFIG_T::in_height);
                    for (int pw = 0; pw < (int)CONFIG_T::pool_width; pw++) {
                        const int iw =
                            autograd::window_tap(ow, CONFIG_T::stride_width, pw, CONFIG_T::pad_left, CONFIG_T::in_width);
                        if (ih < 0 || iw < 0) {
                            continue;
                        }
                        const int index = (ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_filt + c;
                        if (best < 0 || data_in[index] > data_in[best]) {
                            best = index;
                        }
                    }
                }
                if (best >= 0) {
                    acc[best] += acc_t(grads_in[(oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_filt + c]);
                }
            }
        }
    }
    for (int k = 0; k < (int)(CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt); k++) {
        grads_out[k] = IN_GRAD_T(acc[k]);
    }
}

} // namespace nnet

#endif
