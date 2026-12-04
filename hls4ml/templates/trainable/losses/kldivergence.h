#ifndef LOSSES_KLDIVERGENCE_H_
#define LOSSES_KLDIVERGENCE_H_

// Kullback-Leibler divergence of one sample (label distribution y, prediction p), as Keras defines it: the label and the
// prediction are clipped to [1e-7, 1], y' and p', and
//
//   loss = sum_i y'_i ln(y'_i / p'_i)
//
// which is already a sum over the classes (it is Keras' kl_divergence, not n_out times it). The logarithm is
// autograd::fxp_ln, exact to the quantum of the type it is computed in: a type of 32 integer and 48 fractional bits whatever the
// types of CONFIG_T are; every conversion into grad_t and loss_t is one rounding with that type's rounding and saturation.
// CONFIG_T names n_out and the types pred_t, truth_t, grad_t and loss_t.
//
// kl_divergence (any output that is a positive number): the gradient with respect to the prediction is -y'_i / p'_i, and 0
// where the prediction is outside the clip (the gradient of Keras' clip).
//
// kl_divergence_softmax (the output is the softmax of a layer z, p the probabilities the forward softmax computed): fused with the
// softmax like the cross-entropy, the gradient is written for the logits z, so the softmax needs no backward step of its own:
//
//   dloss/dz_j = sum_i (-y'_i / p'_i) p_i (delta_ij - p_j) = p_j S - y'_j          S = sum of the labels
//
// (the terms of the predictions outside the clip left out, as Keras' gradient does).

#include "autograd/fxp_log.h"
#include <ap_fixed.h>

namespace losses {

namespace kld_detail {

typedef ap_fixed<80, 32, AP_RND, AP_SAT> wide_t; // 48 fractional bits: 1e-7 is held to 4e-8 of itself

inline wide_t clip(wide_t value, wide_t low, wide_t high) { return value < low ? low : (value > high ? high : value); }

} // namespace kld_detail

template <class CONFIG_T>
void kl_divergence(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                   const typename CONFIG_T::truth_t truth[CONFIG_T::n_out], typename CONFIG_T::loss_t &loss,
                   typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    using kld_detail::wide_t;

    const wide_t epsilon = wide_t(1e-7);
    const wide_t one = wide_t(1);
    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t p = wide_t(pred[i]);
        const wide_t y = kld_detail::clip(wide_t(truth[i]), epsilon, one);
        const wide_t clipped = kld_detail::clip(p, epsilon, one);
        sum += loss_t(y * wide_t(autograd::fxp_ln(y) - autograd::fxp_ln(clipped)));
        grad[i] = (p >= epsilon && p <= one) ? grad_t(-wide_t(y / clipped)) : grad_t(0);
    }
    loss = sum;
}

template <class CONFIG_T>
void kl_divergence_softmax(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                           const typename CONFIG_T::truth_t truth[CONFIG_T::n_out], typename CONFIG_T::loss_t &loss,
                           typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    using kld_detail::wide_t;

    const wide_t epsilon = wide_t(1e-7);
    const wide_t one = wide_t(1);
    loss_t sum = 0;
    wide_t mass = 0; // the sum of the labels that have a gradient
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t p = wide_t(pred[i]);
        const wide_t y = kld_detail::clip(wide_t(truth[i]), epsilon, one);
        const wide_t clipped = kld_detail::clip(p, epsilon, one);
        sum += loss_t(y * wide_t(autograd::fxp_ln(y) - autograd::fxp_ln(clipped)));
        if (p >= epsilon)
            mass += y;
    }
    for (int j = 0; j < (int)CONFIG_T::n_out; j++) {
#pragma HLS PIPELINE
        const wide_t p = wide_t(pred[j]);
        const wide_t y = kld_detail::clip(wide_t(truth[j]), epsilon, one);
        grad[j] = grad_t(p >= epsilon ? wide_t(p * mass - y) : wide_t(p * mass));
    }
    loss = sum;
}

} // namespace losses

#endif
