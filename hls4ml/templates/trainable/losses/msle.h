#ifndef LOSSES_MSLE_H_
#define LOSSES_MSLE_H_

// Mean-squared-logarithmic-error loss of one sample, as a SUM over the outputs (like losses/mse.h). With y the label and p
// the prediction, both clipped below at 1e-7 as Keras does,
//
//   loss = sum_i (ln(1 + p_i) - ln(1 + y_i))^2          grad_i = dloss/dp_i = 2 (ln(1 + p_i) - ln(1 + y_i)) / (1 + p_i)
//
// which is n_out times Keras' mean_squared_logarithmic_error and its gradient; a prediction below 1e-7 has no gradient (the
// gradient of Keras' maximum). The logarithm is autograd::fxp_ln (fxp_log.h), exact to the quantum of the type it is computed in:
// a type of 32 integer and 32 fractional bits whatever the types of CONFIG_T are; every conversion into grad_t and loss_t is
// one rounding with that type's rounding and saturation. CONFIG_T names n_out and the types pred_t, truth_t, grad_t and loss_t.

#include "autograd/fxp_log.h"
#include <ap_fixed.h>

namespace losses {

template <class CONFIG_T>
void msle(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out], const typename CONFIG_T::truth_t truth[CONFIG_T::n_out],
          typename CONFIG_T::loss_t &loss, typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    typedef ap_fixed<64, 32, AP_RND, AP_SAT> wide_t;

    const wide_t one = wide_t(1);
    const wide_t epsilon = wide_t(1e-7);
    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t p = wide_t(pred[i]);
        const wide_t y = wide_t(truth[i]);
        const bool passes = p >= epsilon; // below it Keras' clip gives the prediction no gradient
        const wide_t shifted_p = one + (passes ? p : epsilon);
        const wide_t shifted_y = one + (y >= epsilon ? y : epsilon);
        const wide_t difference = wide_t(autograd::fxp_ln(shifted_p) - autograd::fxp_ln(shifted_y));
        sum += loss_t(difference * difference);
        grad[i] = passes ? grad_t((difference + difference) / shifted_p) : grad_t(0);
    }
    loss = sum;
}

} // namespace losses

#endif
