#ifndef AUTOGRAD_DEPTHWISE_CONV2D_BACKPROP_H_
#define AUTOGRAD_DEPTHWISE_CONV2D_BACKPROP_H_

// Backward pass of a DepthwiseConv2D layer (depth multiplier 1, channels-last), io_parallel. One filter per channel:
//
//   y[oh][ow][c] = b[c] + sum_{fh,fw} x[ih][iw][c] w[fh][fw][c],   ih = oh * stride_h - pad_top + fh, iw likewise
//
// so, for the gradient g = dL/dy of one sample (taps that fall in the padding are skipped):
//
//   dL/dx[ih][iw][c] += w[fh][fw][c] g[oh][ow][c]       (only when the layer has to pass the gradient on: needs_input_grad)
//   dw[fh][fw][c]    += x[ih][iw][c] g[oh][ow][c]       (summed over the batch, in grad_accum_t)
//   db[c]            += g[oh][ow][c]                    (not formed for a layer without a bias, see types.h: has_bias_of)
//
// A weight lives at (fh * filt_width + fw) * n_chan + c, hls4ml's order for the depthwise kernel. At the last sample of a
// batch (apply_update) the sums are averaged with a rounded shift by batch_log2, cleared and handed to the optimizer
// (optimizer.h), which updates the weights and the bias in place. CONFIG_T is the training config struct of the layer: the
// forward config (in_height, in_width, n_chan, filt_height, filt_width, stride_height, stride_width, pad_top, pad_left,
// out_height, out_width, weight_t, bias_t) plus grad_t, in_grad_t, grad_accum_t, the flags trained and needs_input_grad,
// batch_log2, rule_t and the counts n_weights, n_bias and n_rows. Dilation is not supported.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"
#include "autograd/window.h"

namespace nnet {

namespace depthwise_conv2d_backprop_detail {

template <bool B> struct Flag {};

using autograd::window_tap;

template <class CONFIG_T> inline int weight_index(int fh, int fw, int c) {
    return (fh * (int)CONFIG_T::filt_width + fw) * (int)CONFIG_T::n_chan + c;
}

template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan],
    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    const typename CONFIG_T::weight_t weights[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan], Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    static acc_t acc[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan];
    for (int k = 0; k < (int)(CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan); k++) {
        acc[k] = 0;
    }
    for (int oh = 0; oh < (int)CONFIG_T::out_height; oh++) {
        for (int ow = 0; ow < (int)CONFIG_T::out_width; ow++) {
            for (int fh = 0; fh < (int)CONFIG_T::filt_height; fh++) {
                const int ih = window_tap(oh, CONFIG_T::stride_height, fh, CONFIG_T::pad_top, CONFIG_T::in_height);
                for (int fw = 0; fw < (int)CONFIG_T::filt_width; fw++) {
                    const int iw = window_tap(ow, CONFIG_T::stride_width, fw, CONFIG_T::pad_left, CONFIG_T::in_width);
                    if (ih < 0 || iw < 0) {
                        continue;
                    }
                    for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
                        const int g = (oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_chan + c;
                        acc[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c] +=
                            acc_t(acc_t(autograd::WeightValue<typename CONFIG_T::weight_t>::of(weights[weight_index<CONFIG_T>(fh, fw, c)])) * acc_t(grads_in[g]));
                    }
                }
            }
        }
    }
    for (int k = 0; k < (int)(CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan); k++) {
        grads_out[k] = IN_GRAD_T(acc[k]);
    }
}

// the layer reads the model input, or nothing upstream is trained: no input gradient
template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t[], IN_GRAD_T[], const typename CONFIG_T::weight_t[], Flag<false>) {}

} // namespace depthwise_conv2d_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void depthwise_conv2d_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_chan],
    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    typename CONFIG_T::weight_t weights[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan],
    typename CONFIG_T::bias_t biases[CONFIG_T::n_chan], bool apply_update, const HYPER_T &hyper) {
    using namespace depthwise_conv2d_backprop_detail;
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int n_weights = CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan;

    input_gradient<CONFIG_T>(grads_in, grads_out, weights, Flag<CONFIG_T::needs_input_grad>());
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t weight_sum[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan];
    static acc_t bias_sum[CONFIG_T::n_chan];
    for (int oh = 0; oh < (int)CONFIG_T::out_height; oh++) {
        for (int ow = 0; ow < (int)CONFIG_T::out_width; ow++) {
            if (autograd::has_bias_of<CONFIG_T>::value) {
                for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
                    bias_sum[c] += acc_t(grads_in[(oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_chan + c]);
                }
            }
            for (int fh = 0; fh < (int)CONFIG_T::filt_height; fh++) {
                const int ih = window_tap(oh, CONFIG_T::stride_height, fh, CONFIG_T::pad_top, CONFIG_T::in_height);
                for (int fw = 0; fw < (int)CONFIG_T::filt_width; fw++) {
                    const int iw = window_tap(ow, CONFIG_T::stride_width, fw, CONFIG_T::pad_left, CONFIG_T::in_width);
                    if (ih < 0 || iw < 0) {
                        continue;
                    }
                    for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
                        const int g = (oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_chan + c;
                        weight_sum[weight_index<CONFIG_T>(fh, fw, c)] +=
                            acc_t(acc_t(data_in[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c]) *
                                  acc_t(grads_in[g]));
                    }
                }
            }
        }
    }

    if (apply_update) {
        static acc_t weight_grad[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan];
        static acc_t bias_grad[CONFIG_T::n_chan];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int k = 0; k < n_weights; k++) {
            weight_grad[k] = autograd::rshift_round_sat(weight_sum[k], CONFIG_T::batch_log2);
            weight_sum[k] = 0;
        }
        for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
            bias_grad[c] = autograd::rshift_round_sat(bias_sum[c], CONFIG_T::batch_log2);
            bias_sum[c] = 0;
        }
        optimizer.update(weights, biases, weight_grad, bias_grad, hyper);
    }
}

} // namespace nnet

#endif
