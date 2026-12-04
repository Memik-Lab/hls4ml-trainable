#ifndef AUTOGRAD_AVGPOOL2D_BACKPROP_H_
#define AUTOGRAD_AVGPOOL2D_BACKPROP_H_

// Backward pass of AveragePooling2D, io_parallel, channels-last: the gradient of an output pixel is divided by the number of
// elements of its window and added to every one of them (windows of any size; windows that overlap add up),
//
//   dL/dx[ih][iw][c] += g[oh][ow][c] / count(oh, ow)
//
// where count is the number of taps of the window that lie inside the input, or pool_height * pool_width when the config
// says count_pad (padding counted, as hls4ml's forward pass does then). Nothing is saved from the forward pass and nothing
// is updated. CONFIG_T is the training config struct of the layer: the pooling config (in_height, in_width, n_filt,
// pool_height, pool_width, stride_*, pad_top, pad_left, out_height, out_width, count_pad) plus grad_t, in_grad_t and
// grad_accum_t.

#include "autograd/divisor.h"
#include "autograd/window.h"
#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T>
void avgpool2d_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt],
    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename autograd::divisor_of<acc_t, CONFIG_T::pool_height * CONFIG_T::pool_width>::type divisor_t;
    static acc_t acc[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt];
    for (int k = 0; k < (int)(CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_filt); k++) {
        acc[k] = 0;
    }
    for (int oh = 0; oh < (int)CONFIG_T::out_height; oh++) {
        for (int ow = 0; ow < (int)CONFIG_T::out_width; ow++) {
            int inside = 0;
            for (int ph = 0; ph < (int)CONFIG_T::pool_height; ph++) {
                for (int pw = 0; pw < (int)CONFIG_T::pool_width; pw++) {
                    const int ih =
                        autograd::window_tap(oh, CONFIG_T::stride_height, ph, CONFIG_T::pad_top, CONFIG_T::in_height);
                    const int iw =
                        autograd::window_tap(ow, CONFIG_T::stride_width, pw, CONFIG_T::pad_left, CONFIG_T::in_width);
                    inside += (ih >= 0 && iw >= 0) ? 1 : 0;
                }
            }
            const int count = CONFIG_T::count_pad ? (int)(CONFIG_T::pool_height * CONFIG_T::pool_width) : inside;
            for (int c = 0; c < (int)CONFIG_T::n_filt; c++) {
                const acc_t share =
                    acc_t(acc_t(grads_in[(oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_filt + c]) / divisor_t(count));
                for (int ph = 0; ph < (int)CONFIG_T::pool_height; ph++) {
                    const int ih =
                        autograd::window_tap(oh, CONFIG_T::stride_height, ph, CONFIG_T::pad_top, CONFIG_T::in_height);
                    for (int pw = 0; pw < (int)CONFIG_T::pool_width; pw++) {
                        const int iw =
                            autograd::window_tap(ow, CONFIG_T::stride_width, pw, CONFIG_T::pad_left, CONFIG_T::in_width);
                        if (ih >= 0 && iw >= 0) {
                            acc[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_filt + c] += share;
                        }
                    }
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
