#ifndef LOSSES_COSINE_SIMILARITY_H_
#define LOSSES_COSINE_SIMILARITY_H_

// Cosine-similarity loss of one sample (label y, prediction p), as Keras' cosine_similarity defines it: minus the cosine of
// the angle between them, each vector divided by max(its norm, 1e-7). It is one number per sample (not a sum over the outputs
// that Keras would average, so it is not multiplied by n_out). With ny and np the floored norms and c the cosine
//
//   loss = - (y . p) / (ny np)          grad_i = dloss/dp_i = - y_i / (ny np) + c p_i / np^2
//
// the second term being left out when the norm of p is below the floor (Keras' maximum then has no gradient through the norm:
// the gradient of a zero prediction is -y_i / (ny 1e-7), which saturates grad_t). The work is done in a type of 32 integer and
// 48 fractional bits whatever the types of CONFIG_T are; every conversion into grad_t and loss_t is one rounding with that
// type's rounding and saturation. CONFIG_T names n_out and the types pred_t, truth_t, grad_t and loss_t.

#include "autograd/fxp_utils.h"
#include <ap_fixed.h>

namespace losses {

template <class CONFIG_T>
void cosine_similarity(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out],
                       const typename CONFIG_T::truth_t truth[CONFIG_T::n_out], typename CONFIG_T::loss_t &loss,
                       typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef ap_fixed<80, 32, AP_RND, AP_SAT> wide_t;

    const wide_t floor = wide_t(1e-7);
    wide_t label_square = 0, prediction_square = 0, dot = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t y = wide_t(truth[i]);
        const wide_t p = wide_t(pred[i]);
        label_square += wide_t(y * y);
        prediction_square += wide_t(p * p);
        dot += wide_t(y * p);
    }
    const wide_t label_norm_raw = autograd::fxp_sqrt<wide_t>(label_square);
    const wide_t prediction_norm_raw = autograd::fxp_sqrt<wide_t>(prediction_square);
    const bool prediction_floored = prediction_norm_raw < floor;
    // 1 / norm, each on its own: the product of two floored norms (1e-14) is zero in this type, their inverses are not
    const wide_t inverse_label = wide_t(wide_t(1) / (label_norm_raw < floor ? floor : label_norm_raw));
    const wide_t inverse_prediction = wide_t(wide_t(1) / (prediction_floored ? floor : prediction_norm_raw));
    const wide_t cosine = wide_t(wide_t(dot * inverse_label) * inverse_prediction);
    const wide_t slope = wide_t(cosine * inverse_prediction);
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t first = wide_t(wide_t(wide_t(truth[i]) * inverse_label) * inverse_prediction);
        const wide_t second = prediction_floored ? wide_t(0) : wide_t(slope * wide_t(wide_t(pred[i]) * inverse_prediction));
        grad[i] = grad_t(wide_t(second - first));
    }
    loss = typename CONFIG_T::loss_t(-cosine);
}

} // namespace losses

#endif
