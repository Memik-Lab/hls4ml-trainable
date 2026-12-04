#ifndef AUTOGRAD_CONV2D_BACKPROP_H_
#define AUTOGRAD_CONV2D_BACKPROP_H_

// Backward pass of a Conv2D layer, io_parallel, channels-last. For y[oh][ow][f] = b[f] + sum W[fh][fw][c][f] x[ih][iw][c]
// with ih = oh stride_height + fh - pad_top and iw = ow stride_width + fw - pad_left (taps outside the input read zeros),
// and the gradient g = dL/dy of one sample:
//
//   dL/dx[ih][iw][c]  = sum over the taps that read it of W[fh][fw][c][f] g[oh][ow][f]   (only when needs_input_grad)
//   dW[fh][fw][c][f] += sum over (oh, ow) of x[ih][iw][c] g[oh][ow][f]                   (summed over the batch,
//   grad_accum_t) db[f]            += sum over (oh, ow) of g[oh][ow][f]
//
// At the last sample of a batch (apply_update) the sums are averaged with a rounded shift by batch_log2, cleared, and handed
// to the optimizer, which updates weights and bias in place (optimizer.h). CONFIG_T is the training config struct of the
// layer: the forward config of the convolution (in_height, in_width, n_chan, filt_height, filt_width, n_filt, stride_*,
// pad_top, pad_left, out_height, out_width, weight_t, bias_t) plus grad_t, in_grad_t, grad_accum_t, the flags trained and
// needs_input_grad, batch_log2, rule_t, and the counts n_weights and n_bias. Flat tensors are (height, width, channel) in
// row-major order; the weights are Keras' (filt_height, filt_width, n_chan, n_filt) or, when the config says
// weights_transposed (Resource strategy), (n_filt, filt_height, filt_width, n_chan). Dilation is not supported.
//
// Weights in one memory (serial_weights, the Resource strategy): the input gradient takes one weight a cycle, in one loop
// over all the terms. The terms and the order of the additions are those of the nested loops of the Latency strategy, so the
// values are the same.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"
#include "autograd/window.h"

namespace nnet {

namespace conv2d_backprop_detail {

template <bool B> struct Flag {};

template <class CONFIG_T> inline int weight_index(int fh, int fw, int c, int f) {
    if (autograd::weights_transposed_of<CONFIG_T>::value) {
        return ((f * (int)CONFIG_T::filt_height + fh) * (int)CONFIG_T::filt_width + fw) * (int)CONFIG_T::n_chan + c;
    }
    return ((fh * (int)CONFIG_T::filt_width + fw) * (int)CONFIG_T::n_chan + c) * (int)CONFIG_T::n_filt + f;
}

using autograd::window_tap;

// acc[ih][iw][c] += the sum over the filters of W[fh][fw][c][f] g[oh][ow][f], for every tap of every position: the nested loops
template <class CONFIG_T>
inline void add_taps(const typename CONFIG_T::grad_t *grads_in, const typename CONFIG_T::weight_t *weights,
                     typename CONFIG_T::grad_accum_t *acc, Flag<false>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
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
                        acc_t sum = 0;
                        for (int f = 0; f < (int)CONFIG_T::n_filt; f++) {
                            const int g = (oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_filt + f;
                            sum += acc_t(acc_t(autograd::WeightValue<typename CONFIG_T::weight_t>::of(
                                             weights[weight_index<CONFIG_T>(fh, fw, c, f)])) *
                                         acc_t(grads_in[g]));
                        }
                        acc[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c] += sum;
                    }
                }
            }
        }
    }
}

// the same for weights in one memory (serial_weights): one loop over all the terms, one weight a cycle, so that nothing is
// lost between taps. The terms and the order of the additions are those of the loops above.
template <class CONFIG_T>
inline void add_taps(const typename CONFIG_T::grad_t *grads_in, const typename CONFIG_T::weight_t *weights,
                     typename CONFIG_T::grad_accum_t *acc, Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    static const int FILTERS = CONFIG_T::n_filt;
    static const int TERMS = CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::filt_height * CONFIG_T::filt_width *
                             CONFIG_T::n_chan * CONFIG_T::n_filt;
    int oh = 0, ow = 0, fh = 0, fw = 0, c = 0, f = 0;
    acc_t sum = 0; // over the filters of one tap and channel
    for (int s = 0; s < TERMS; s++) {
#pragma HLS PIPELINE II = 1
// a place of acc is written once for a tap and channel, so two writes of it are FILTERS iterations apart or more
#pragma HLS DEPENDENCE variable = acc type = inter direction = RAW distance = FILTERS dependent = true
        const int ih = window_tap(oh, CONFIG_T::stride_height, fh, CONFIG_T::pad_top, CONFIG_T::in_height);
        const int iw = window_tap(ow, CONFIG_T::stride_width, fw, CONFIG_T::pad_left, CONFIG_T::in_width);
        if (f == 0) {
            sum = 0;
        }
        if (ih >= 0 && iw >= 0) { // a tap in the padding is left out
            const int g = (oh * (int)CONFIG_T::out_width + ow) * FILTERS + f;
            const int w = weight_index<CONFIG_T>(fh, fw, c, f);
            sum += acc_t(acc_t(autograd::WeightValue<typename CONFIG_T::weight_t>::of(weights[w])) * acc_t(grads_in[g]));
            if (f == FILTERS - 1) {
                acc[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c] += sum;
            }
        }
        if (++f == FILTERS) {
            f = 0;
            if (++c == (int)CONFIG_T::n_chan) {
                c = 0;
                if (++fw == (int)CONFIG_T::filt_width) {
                    fw = 0;
                    if (++fh == (int)CONFIG_T::filt_height) {
                        fh = 0;
                        if (++ow == (int)CONFIG_T::out_width) {
                            ow = 0;
                            oh++;
                        }
                    }
                }
            }
        }
    }
}

template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt],
                    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
                    const typename CONFIG_T::weight_t
                        weights[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan * CONFIG_T::n_filt],
                    Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    static acc_t acc[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan];
    for (int k = 0; k < (int)(CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan); k++) {
        acc[k] = 0;
    }
    add_taps<CONFIG_T>(grads_in, weights, acc, Flag<autograd::serial_weights_of<CONFIG_T>::value>());
    for (int k = 0; k < (int)(CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan); k++) {
        grads_out[k] = IN_GRAD_T(acc[k]);
    }
}

// the layer reads the model input, or nothing upstream is trained: no input gradient
template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t[], IN_GRAD_T[], const typename CONFIG_T::weight_t[], Flag<false>) {}

} // namespace conv2d_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void conv2d_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt],
    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    typename CONFIG_T::weight_t weights[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan * CONFIG_T::n_filt],
    typename CONFIG_T::bias_t biases[CONFIG_T::n_filt], bool apply_update, const HYPER_T &hyper) {
    using namespace conv2d_backprop_detail;
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int n_weights = CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan * CONFIG_T::n_filt;

    input_gradient<CONFIG_T>(grads_in, grads_out, weights, Flag<CONFIG_T::needs_input_grad>());
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t weight_sum[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan * CONFIG_T::n_filt];
    static acc_t bias_sum[CONFIG_T::n_filt];
    for (int oh = 0; oh < (int)CONFIG_T::out_height; oh++) {
        for (int ow = 0; ow < (int)CONFIG_T::out_width; ow++) {
            if (autograd::has_bias_of<CONFIG_T>::value) {
                for (int f = 0; f < (int)CONFIG_T::n_filt; f++) {
                    bias_sum[f] += acc_t(grads_in[(oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_filt + f]);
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
                        const acc_t x = acc_t(data_in[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c]);
                        for (int f = 0; f < (int)CONFIG_T::n_filt; f++) {
                            const acc_t g =
                                acc_t(grads_in[(oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_filt + f]);
                            weight_sum[weight_index<CONFIG_T>(fh, fw, c, f)] += acc_t(x * g);
                        }
                    }
                }
            }
        }
    }

    if (apply_update) {
        static acc_t weight_grad[CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan * CONFIG_T::n_filt];
        static acc_t bias_grad[CONFIG_T::n_filt];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int k = 0; k < n_weights; k++) {
            weight_grad[k] = autograd::rshift_round_sat(weight_sum[k], CONFIG_T::batch_log2);
            weight_sum[k] = 0;
        }
        for (int f = 0; f < (int)CONFIG_T::n_filt; f++) {
            bias_grad[f] = autograd::rshift_round_sat(bias_sum[f], CONFIG_T::batch_log2);
            bias_sum[f] = 0;
        }
        optimizer.update(weights, biases, weight_grad, bias_grad, hyper);
    }
}

} // namespace nnet

#endif
