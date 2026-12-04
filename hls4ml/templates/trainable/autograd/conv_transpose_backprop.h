#ifndef AUTOGRAD_CONV_TRANSPOSE_BACKPROP_H_
#define AUTOGRAD_CONV_TRANSPOSE_BACKPROP_H_

// Backward pass of Conv1DTranspose and Conv2DTranspose (a 1D layer is a 2D one of height 1), io_parallel, channels-last,
// Latency strategy. hls4ml computes a transposed convolution in blocks of stride_height x stride_width output positions, one
// block per input position, and keeps its weights as a matrix (conv_transpose.h): a row for each input channel of each
// kernel element, the elements ordered by group (the position of their product within a block), and a column for each
// filter. Slot s is a kernel element (its rows s n_chan .. s n_chan + n_chan - 1), in the group group_of[s n_chan] of the
// block, reading the input slot_shift_height[s] rows and slot_shift_width[s] columns before the block. So, for the block
// (bh, bw) and slot s,
//
//   input   (ih, iw) = (bh - slot_shift_height[s], bw - slot_shift_width[s])        (outside the input: reads zero)
//   output  (oh, ow) = (bh stride_height + gh - crop_top, bw stride_width + gw - crop_left)   with group = gh stride_width +
//   gw
//                                                                                 (outside the output: cropped)
//   y[oh][ow][f] += W[s n_chan + c][f] x[ih][iw][c]
//
// and the gradient g = dL/dy of one sample is
//
//   dL/dx[ih][iw][c]    = sum over the blocks and slots that read it of W[s n_chan + c][f] g[oh][ow][f]   (needs_input_grad)
//   dW[s n_chan + c][f] += sum over the blocks of x[ih][iw][c] g[oh][ow][f]                     (summed over the batch)
//   db[f]               += sum over the output pixels of g[oh][ow][f]
//
// At the last sample of a batch (apply_update) the sums are averaged with a rounded shift by batch_log2, cleared, and handed
// to the optimizer, which updates weights and bias in place (optimizer.h); the weights are updated in the layout of the
// matrix, element k with the sum k. CONFIG_T is the training config struct of the layer: the forward config (the sizes,
// stride_*, crop_*, first_block_*, n_blocks_*, n_buf, group_of, slot_shift_*, weight_t, bias_t) plus grad_t, in_grad_t,
// grad_accum_t, the flags trained and needs_input_grad, batch_log2, rule_t, and the counts n_weights (n_buf n_filt) and
// n_bias. Resource strategy (which stores the matrix transposed) is not supported.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"

namespace nnet {

namespace conv_transpose_backprop_detail {

template <bool B> struct Flag {};

// whether block (bh, bw), slot s has an output pixel (not cropped) and, if so, which
template <class CONFIG_T> inline bool output_of(int bh, int bw, int slot, int &oh, int &ow) {
    const int group = (int)CONFIG_T::group_of[slot * CONFIG_T::n_chan];
    oh = bh * (int)CONFIG_T::stride_height + group / (int)CONFIG_T::stride_width - (int)CONFIG_T::crop_top;
    ow = bw * (int)CONFIG_T::stride_width + group % (int)CONFIG_T::stride_width - (int)CONFIG_T::crop_left;
    return oh >= 0 && oh < (int)CONFIG_T::out_height && ow >= 0 && ow < (int)CONFIG_T::out_width;
}

template <class CONFIG_T> inline bool input_of(int bh, int bw, int slot, int &ih, int &iw) {
    ih = bh - (int)CONFIG_T::slot_shift_height[slot];
    iw = bw - (int)CONFIG_T::slot_shift_width[slot];
    return ih >= 0 && ih < (int)CONFIG_T::in_height && iw >= 0 && iw < (int)CONFIG_T::in_width;
}

// the gradient of the input: the weights seen from the output pixel
template <class CONFIG_T, class IN_GRAD_T>
void input_gradient(const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt],
                    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
                    const typename CONFIG_T::weight_t weights[CONFIG_T::n_buf * CONFIG_T::n_filt], Flag<true>) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    const int n_slots = CONFIG_T::n_buf / CONFIG_T::n_chan;
    static acc_t acc[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan];
    for (int k = 0; k < (int)(CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan); k++) {
        acc[k] = 0;
    }
    for (int bh = (int)CONFIG_T::first_block_height; bh < (int)(CONFIG_T::first_block_height + CONFIG_T::n_blocks_height);
         bh++) {
        for (int bw = (int)CONFIG_T::first_block_width; bw < (int)(CONFIG_T::first_block_width + CONFIG_T::n_blocks_width);
             bw++) {
            for (int slot = 0; slot < n_slots; slot++) {
                int oh, ow, ih, iw;
                if (!output_of<CONFIG_T>(bh, bw, slot, oh, ow) || !input_of<CONFIG_T>(bh, bw, slot, ih, iw)) {
                    continue;
                }
                for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
                    for (int f = 0; f < (int)CONFIG_T::n_filt; f++) {
                        acc[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c] +=
                            acc_t(acc_t(weights[(slot * (int)CONFIG_T::n_chan + c) * (int)CONFIG_T::n_filt + f]) *
                                  acc_t(grads_in[(oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_filt + f]));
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

} // namespace conv_transpose_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T>
void conv_transpose_backpass(
    const typename CONFIG_T::grad_t grads_in[CONFIG_T::out_height * CONFIG_T::out_width * CONFIG_T::n_filt],
    IN_GRAD_T grads_out[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    const DATA_T data_in[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    typename CONFIG_T::weight_t weights[CONFIG_T::n_buf * CONFIG_T::n_filt],
    typename CONFIG_T::bias_t bias[CONFIG_T::n_filt], bool apply_update, const HYPER_T &hyper) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    using namespace conv_transpose_backprop_detail;
    const int n_slots = CONFIG_T::n_buf / CONFIG_T::n_chan;

    input_gradient<CONFIG_T>(grads_in, grads_out, weights, Flag<CONFIG_T::needs_input_grad>());
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t weight_sum[CONFIG_T::n_buf * CONFIG_T::n_filt];
    static acc_t bias_sum[CONFIG_T::n_filt];
    for (int bh = (int)CONFIG_T::first_block_height; bh < (int)(CONFIG_T::first_block_height + CONFIG_T::n_blocks_height);
         bh++) {
        for (int bw = (int)CONFIG_T::first_block_width; bw < (int)(CONFIG_T::first_block_width + CONFIG_T::n_blocks_width);
             bw++) {
            for (int slot = 0; slot < n_slots; slot++) {
                int oh, ow, ih, iw;
                if (!output_of<CONFIG_T>(bh, bw, slot, oh, ow) || !input_of<CONFIG_T>(bh, bw, slot, ih, iw)) {
                    continue;
                }
                for (int c = 0; c < (int)CONFIG_T::n_chan; c++) {
                    for (int f = 0; f < (int)CONFIG_T::n_filt; f++) {
                        weight_sum[(slot * (int)CONFIG_T::n_chan + c) * (int)CONFIG_T::n_filt + f] +=
                            acc_t(acc_t(data_in[(ih * (int)CONFIG_T::in_width + iw) * (int)CONFIG_T::n_chan + c]) *
                                  acc_t(grads_in[(oh * (int)CONFIG_T::out_width + ow) * (int)CONFIG_T::n_filt + f]));
                    }
                }
            }
        }
    }
    for (int p = 0; p < (int)(CONFIG_T::out_height * CONFIG_T::out_width); p++) {
        for (int f = 0; f < (int)CONFIG_T::n_filt; f++) {
            bias_sum[f] += acc_t(grads_in[p * (int)CONFIG_T::n_filt + f]);
        }
    }

    if (apply_update) {
        static acc_t weight_grad[CONFIG_T::n_buf * CONFIG_T::n_filt];
        static acc_t bias_grad[CONFIG_T::n_filt];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int k = 0; k < (int)(CONFIG_T::n_buf * CONFIG_T::n_filt); k++) {
            weight_grad[k] = autograd::rshift_round_sat(weight_sum[k], CONFIG_T::batch_log2);
            weight_sum[k] = 0;
        }
        for (int f = 0; f < (int)CONFIG_T::n_filt; f++) {
            // a layer without a bias (use_bias=False) has a zero one that is not trained
            bias_grad[f] = autograd::has_bias_of<CONFIG_T>::value
                               ? autograd::rshift_round_sat(bias_sum[f], CONFIG_T::batch_log2)
                               : acc_t(0);
            bias_sum[f] = 0;
        }
        optimizer.update(weights, bias, weight_grad, bias_grad, hyper);
    }
}

} // namespace nnet

#endif
