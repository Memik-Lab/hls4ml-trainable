#ifndef LOSSES_MAE_H_
#define LOSSES_MAE_H_

// Mean-absolute-error loss of one sample, as a SUM over the outputs (like losses/mse.h: averaging over the outputs would cost
// precision in fixed point, and the batch average is taken once, by the optimizer). With y the label and p the prediction
//
//   loss = sum_i |y_i - p_i|          grad_i = dloss/dp_i = -sign(y_i - p_i)
//
// which is n_out times Keras' mean_absolute_error and its gradient (Keras' abs has the gradient 0 where the prediction is
// exact, and so has this kernel). CONFIG_T names n_out and the types pred_t, truth_t, grad_t (the gradient with respect to
// the output layer's output) and loss_t. The two values are compared as they are, so that a difference smaller than a
// quantum of grad_t still has its sign; the difference is exact (ap_fixed subtraction widens) and is rounded once, into
// loss_t, with that type's rounding and saturation.

#include <ap_fixed.h>

namespace losses {

template <class CONFIG_T>
void mae(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out], const typename CONFIG_T::truth_t truth[CONFIG_T::n_out],
         typename CONFIG_T::loss_t &loss, typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;

    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const bool above = truth[i] > pred[i];
        const bool below = truth[i] < pred[i];
        grad[i] = above ? grad_t(-1) : (below ? grad_t(1) : grad_t(0));
        sum += loss_t(above ? (truth[i] - pred[i]) : (pred[i] - truth[i]));
    }
    loss = sum;
}

} // namespace losses

#endif
