#ifndef LOSSES_MSE_H_
#define LOSSES_MSE_H_

// Mean-squared-error loss of one sample, as a SUM over the outputs (not the mean): averaging over the outputs would cost
// precision in fixed point, and the batch average is taken once, by the optimizer. With y the label and p the prediction
//
//   loss = sum_i (y_i - p_i)^2        grad_i = dloss/dp_i = -2 (y_i - p_i)
//
// which is n_out times Keras' mean_squared_error and its gradient. CONFIG_T names n_out and the types pred_t, truth_t,
// grad_t (the gradient with respect to the output layer's output) and loss_t. The difference is taken in grad_t, the square
// and the sum in loss_t; every conversion into a narrower type uses that type's own rounding and saturation.

#include <ap_fixed.h>

namespace losses {

template <class CONFIG_T>
void mse(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out], const typename CONFIG_T::truth_t truth[CONFIG_T::n_out],
         typename CONFIG_T::loss_t &loss, typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;

    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const grad_t diff = grad_t(truth[i]) - grad_t(pred[i]);
        grad[i] = grad_t(-(diff + diff));
        sum += loss_t(diff * diff);
    }
    loss = sum;
}

} // namespace losses

#endif
