#ifndef LOSSES_CATEGORICAL_CROSSENTROPY_H_
#define LOSSES_CATEGORICAL_CROSSENTROPY_H_

// Categorical cross-entropy of one sample, fused with the softmax that precedes it. With p the probabilities (the output of
// the softmax layer, as the forward pass computed them) and y the label (one-hot or soft)
//
//   loss = - sum_i y_i ln(p_i)          grad_i = dloss/dz_i = p_i - y_i
//
// where z are the logits, the input of the softmax: the gradient of the loss is written for the logits, so the softmax needs
// no backward step of its own (it is the layer feeding the loss, see layers/softmax.py). CONFIG_T names n_out and the types
// pred_t (of p), truth_t, grad_t (of the gradient with respect to the logits) and loss_t. As in Keras, a probability below
// 1e-7 is clipped for the log. The log is autograd::fxp_log_pos (3-term series after range reduction: within 0.03 per unit
// of label mass, at worst where p is a power of two), so the loss value, which is only reported, is that accurate; the
// gradient involves no approximation.
//
// The same file has the two variants of it, both fused with the softmax like the cross-entropy (the gradient is written for the
// logits), with the logarithm of autograd::fxp_ln (fxp_log.h, exact to the quantum of the type it is computed in, here a type of
// 32 integer and 48 fractional bits whatever the types of CONFIG_T are):
//
//   sparse_categorical_crossentropy: the label is the index of the class, one number (CONFIG_T::n_truth = 1, truth_t an int):
//       loss = - ln(p_label)    grad_i = p_i - [i = label]       a label outside [0, n_out) gives loss 0 and gradient 0
//   categorical_focal_crossentropy at Keras' defaults (alpha 0.25, gamma 2), the probabilities clipped to [1e-7, 1 - 1e-7]:
//       loss = alpha sum_i (1 - p_i)^2 (- y_i ln p_i)
//       grad_k = h_k - p_k sum_i h_i,   h_i = alpha y_i (1 - p_i) (2 p_i ln p_i - (1 - p_i))   (0 where p_i is clipped)
//     (the gradient with respect to the logits z through the softmax: dloss/dz_k = sum_i dloss/dp_i p_i (delta_ik - p_k)).

#include "autograd/fxp_log.h"
#include "autograd/fxp_utils.h"
#include <ap_fixed.h>

namespace losses {

template <class CONFIG_T>
void categorical_crossentropy(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                              const typename CONFIG_T::truth_t truth[CONFIG_T::n_out], typename CONFIG_T::loss_t &loss,
                              typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;

    const loss_t floor = loss_t(1e-7);
    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const loss_t p = loss_t(pred[i]);
        const loss_t y = loss_t(truth[i]);
        grad[i] = grad_t(p - y);
        sum -= loss_t(y * autograd::fxp_log_pos(p < floor ? floor : p));
    }
    loss = sum;
}

namespace cce_detail {

typedef ap_fixed<80, 32, AP_RND, AP_SAT> wide_t;

inline wide_t clip(wide_t value, wide_t low, wide_t high) { return value < low ? low : (value > high ? high : value); }

} // namespace cce_detail

template <class CONFIG_T>
void sparse_categorical_crossentropy(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                                     const typename CONFIG_T::truth_t truth[CONFIG_T::n_truth],
                                     typename CONFIG_T::loss_t &loss, typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    using cce_detail::wide_t;

    const int label = (int)truth[0];
    const bool valid = label >= 0 && label < (int)CONFIG_T::n_out;
    const wide_t floor = wide_t(1e-7);
    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const loss_t p = loss_t(pred[i]);
        if (!valid) {
            grad[i] = grad_t(0);
        } else if (i == label) {
            grad[i] = grad_t(p - loss_t(1));
            const wide_t probability = wide_t(pred[i]);
            sum = loss_t(-autograd::fxp_ln(probability < floor ? floor : probability));
        } else {
            grad[i] = grad_t(p);
        }
    }
    loss = sum;
}

template <class CONFIG_T>
void categorical_focal_crossentropy(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                                    const typename CONFIG_T::truth_t truth[CONFIG_T::n_out],
                                    typename CONFIG_T::loss_t &loss, typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    using cce_detail::wide_t;

    const wide_t alpha = wide_t(0.25);
    const wide_t epsilon = wide_t(1e-7);
    const wide_t upper = wide_t(1) - epsilon;
    wide_t h[CONFIG_T::n_out];
    wide_t h_sum = 0;
    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t p = wide_t(pred[i]);
        const wide_t y = wide_t(truth[i]);
        const wide_t clipped = cce_detail::clip(p, epsilon, upper);
        const wide_t log_p = autograd::fxp_ln(clipped);
        const wide_t one_minus = wide_t(1) - clipped;
        sum += loss_t(alpha * wide_t(one_minus * one_minus) * wide_t(-y * log_p));
        h[i] = (p >= epsilon && p <= upper)
                   ? wide_t(alpha * y * one_minus * wide_t(wide_t(2) * wide_t(clipped * log_p) - one_minus))
                   : wide_t(0);
        h_sum += h[i];
    }
    for (int k = 0; k < (int)CONFIG_T::n_out; k++) {
#pragma HLS PIPELINE
        grad[k] = grad_t(h[k] - wide_t(wide_t(pred[k]) * h_sum));
    }
    loss = sum;
}

} // namespace losses

#endif
