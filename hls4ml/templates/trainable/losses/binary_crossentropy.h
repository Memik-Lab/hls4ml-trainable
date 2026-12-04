#ifndef LOSSES_BINARY_CROSSENTROPY_H_
#define LOSSES_BINARY_CROSSENTROPY_H_

// Binary cross-entropy of one sample, as a SUM over the outputs (like losses/mse.h: n_out times Keras' mean over the last
// axis), plain and focal, on a sigmoid output (fused with the sigmoid) or from logits. With y the label (hard or soft), z the
// logit and p = sigmoid(z) the probability:
//
//   bce(p, y) = - (y ln p' + (1 - y) ln(1 - p')),  p' = p clipped to [1e-7, 1 - 1e-7]     (as Keras does)
//   bce(z, y) = max(z, 0) - z y + ln(1 + e^-|z|)                                           (the same, stable, from the logit)
//
//   binary_crossentropy / binary_crossentropy_from_logits:     loss = sum_i bce_i      grad_i = dloss/dz_i = p_i - y_i
//   binary_focal_crossentropy / ..._from_logits (Keras' defaults, gamma 2, no class balancing, no label smoothing):
//       loss = sum_i (1 - p_t)^2 bce_i,  p_t = y p + (1 - y)(1 - p)
//       grad_i = (1 - p_t)^2 (p - y) - 2 (1 - p_t) (2 y - 1) p (1 - p) bce_i     (no division)
//
// The plain and the focal kernel without ``_from_logits`` are fused with the sigmoid that precedes them, like the softmax with
// the cross-entropy: the model's output is a sigmoid layer, ``pred`` holds its output p (as the forward pass computed it) and the
// gradient is written for the layer that feeds the sigmoid (see layers/sigmoid.py: the output sigmoid is an identity for the
// backward walk). The gradient is the exact derivative: also where p is clipped for the value (Keras recovers the logits of a
// sigmoid output and has p - y there too). The ``_from_logits`` kernels read the logits z (the output of the model has no
// sigmoid) and take sigmoid(z) themselves; the gradient is with respect to z, the output of the model.
//
// The logarithm, the exponential and the sigmoid are autograd::fxp_ln, fxp_exp_neg and fxp_sigmoid (fxp_log.h, fxp_exp.h), exact
// to the quantum of the type they are computed in: a type of 32 integer and 48 fractional bits whatever the types of CONFIG_T are;
// every conversion into grad_t and loss_t is one rounding with that type's rounding and saturation. CONFIG_T names n_out and the
// types pred_t, truth_t, grad_t and loss_t.

#include "autograd/fxp_exp.h"
#include "autograd/fxp_log.h"
#include <ap_fixed.h>

namespace losses {

namespace bce_detail {

typedef ap_fixed<80, 32, AP_RND, AP_SAT> wide_t;

inline wide_t cross_entropy_of_probability(wide_t p, wide_t y) {
    const wide_t epsilon = wide_t(1e-7);
    const wide_t upper = wide_t(1) - epsilon;
    const wide_t clipped = p < epsilon ? epsilon : (p > upper ? upper : p);
    return wide_t(-wide_t(wide_t(y * autograd::fxp_ln(clipped)) + wide_t(wide_t(1 - y) * autograd::fxp_ln(wide_t(1 - clipped)))));
}

inline wide_t cross_entropy_of_logit(wide_t z, wide_t y) {
    const wide_t magnitude = z < 0 ? wide_t(-z) : z;
    return wide_t(wide_t(z > 0 ? z : wide_t(0)) - wide_t(z * y) + autograd::fxp_softplus_tail(magnitude));
}

// the focal loss of Keras' default gamma = 2: (1 - p_t)^2 bce, and its gradient with respect to the logit
inline wide_t focal_factor(wide_t p, wide_t y) {
    const wide_t one_minus = wide_t(1) - wide_t(wide_t(y * p) + wide_t(wide_t(1 - y) * wide_t(1 - p)));
    return one_minus;
}

inline wide_t focal_gradient(wide_t p, wide_t y, wide_t bce) {
    const wide_t one_minus = focal_factor(p, y);
    const wide_t squared = wide_t(one_minus * one_minus);
    const wide_t slope = wide_t(p * wide_t(1 - p)); // dp/dz
    return wide_t(wide_t(squared * wide_t(p - y)) - wide_t(wide_t(2) * wide_t(one_minus * wide_t(wide_t(2 * y - 1) * wide_t(slope * bce)))));
}

} // namespace bce_detail

template <class CONFIG_T>
void binary_crossentropy(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                         const typename CONFIG_T::truth_t truth[CONFIG_T::n_out], typename CONFIG_T::loss_t &loss,
                         typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    using bce_detail::wide_t;

    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t p = wide_t(pred[i]);
        const wide_t y = wide_t(truth[i]);
        grad[i] = grad_t(wide_t(p - y));
        sum += loss_t(bce_detail::cross_entropy_of_probability(p, y));
    }
    loss = sum;
}

template <class CONFIG_T>
void binary_focal_crossentropy(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                               const typename CONFIG_T::truth_t truth[CONFIG_T::n_out], typename CONFIG_T::loss_t &loss,
                               typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    using bce_detail::wide_t;

    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t p = wide_t(pred[i]);
        const wide_t y = wide_t(truth[i]);
        const wide_t bce = bce_detail::cross_entropy_of_probability(p, y);
        const wide_t factor = bce_detail::focal_factor(p, y);
        grad[i] = grad_t(bce_detail::focal_gradient(p, y, bce));
        sum += loss_t(wide_t(factor * factor) * bce);
    }
    loss = sum;
}

template <class CONFIG_T>
void binary_crossentropy_from_logits(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                                     const typename CONFIG_T::truth_t truth[CONFIG_T::n_out],
                                     typename CONFIG_T::loss_t &loss, typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    using bce_detail::wide_t;

    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t z = wide_t(pred[i]);
        const wide_t y = wide_t(truth[i]);
        grad[i] = grad_t(wide_t(autograd::fxp_sigmoid(z) - y));
        sum += loss_t(bce_detail::cross_entropy_of_logit(z, y));
    }
    loss = sum;
}

template <class CONFIG_T>
void binary_focal_crossentropy_from_logits(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                                           const typename CONFIG_T::truth_t truth[CONFIG_T::n_out],
                                           typename CONFIG_T::loss_t &loss, typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    using bce_detail::wide_t;

    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t z = wide_t(pred[i]);
        const wide_t y = wide_t(truth[i]);
        const wide_t p = autograd::fxp_sigmoid(z);
        const wide_t bce = bce_detail::cross_entropy_of_logit(z, y);
        const wide_t factor = bce_detail::focal_factor(p, y);
        grad[i] = grad_t(bce_detail::focal_gradient(p, y, bce));
        sum += loss_t(wide_t(factor * factor) * bce);
    }
    loss = sum;
}

} // namespace losses

#endif
