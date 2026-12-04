#ifndef AUTOGRAD_UPSAMPLE_BACKPROP_H_
#define AUTOGRAD_UPSAMPLE_BACKPROP_H_

// Backward pass of UpSampling1D and UpSampling2D (nearest neighbour), io_parallel, channels-last: every input pixel was
// copied to a block of (new_height / height) x (new_width / width) output pixels, so its gradient is the sum of the
// gradients of the block,
//
//   dL/dx[ih][iw][c] = sum over (dh, dw) of g[ih fh + dh][iw fw + dw][c]      fh = new_height / height, fw = new_width /
//   width
//
// (integer factors, unequal factors allowed; a 1D upsampling is the case height = new_height = 1). Nothing is saved from the
// forward pass and nothing is updated. CONFIG_T is the Resize config of hls4ml (height, width, n_chan, new_height,
// new_width) plus grad_t, in_grad_t and grad_accum_t; the sum is formed in grad_accum_t and converted to in_grad_t.

#include <ap_fixed.h>

namespace nnet {

template <class CONFIG_T, class IN_GRAD_T>
void upsample_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::new_height * CONFIG_T::new_width * CONFIG_T::n_chan],
    IN_GRAD_T grads_out[CONFIG_T::height * CONFIG_T::width * CONFIG_T::n_chan]) {
    static_assert(CONFIG_T::new_height % CONFIG_T::height == 0 && CONFIG_T::new_width % CONFIG_T::width == 0,
                  "the upsampling factors are integers");
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int factor_h = CONFIG_T::new_height / CONFIG_T::height;
    const int factor_w = CONFIG_T::new_width / CONFIG_T::width;
    for (int ih = 0; ih < (int)CONFIG_T::height; ih++) {
        for (int iw = 0; iw < (int)CONFIG_T::width; iw++) {
            for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
                acc_t sum = 0;
                for (int dh = 0; dh < factor_h; dh++) {
                    for (int dw = 0; dw < factor_w; dw++) {
                        const int oh = ih * factor_h + dh;
                        const int ow = iw * factor_w + dw;
                        sum += acc_t(grads_in[(oh * (int)CONFIG_T::new_width + ow) * (int)CONFIG_T::n_chan + c]);
                    }
                }
                grads_out[(ih * (int)CONFIG_T::width + iw) * (int)CONFIG_T::n_chan + c] = IN_GRAD_T(sum);
            }
        }
    }
}

} // namespace nnet

#endif
