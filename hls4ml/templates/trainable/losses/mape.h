#ifndef LOSSES_MAPE_H_
#define LOSSES_MAPE_H_

// Mean-absolute-percentage-error loss of one sample, as a SUM over the outputs (like losses/mse.h). With y the label and p
// the prediction
//
//   loss = sum_i 100 |y_i - p_i| / max(|y_i|, 1e-7)          grad_i = dloss/dp_i = -100 sign(y_i - p_i) / max(|y_i|, 1e-7)
//
// which is n_out times Keras' mean_absolute_percentage_error and its gradient (0 where the prediction is exact). The
// denominator is floored at 1e-7 as Keras does, so a label of 0 gives a gradient of +-1e9: it saturates grad_t (the sign is
// right) and the loss saturates loss_t. The division is done in a type of 32 integer and 32 fractional bits whatever the types
// of CONFIG_T are (1e-7 is zero in most of them), and every conversion into grad_t and loss_t is one rounding with that type's
// rounding and saturation. CONFIG_T names n_out and the types pred_t, truth_t, grad_t and loss_t.

#include <ap_fixed.h>

namespace losses {

template <class CONFIG_T>
void mape(const typename CONFIG_T::pred_t pred[CONFIG_T::n_out], const typename CONFIG_T::truth_t truth[CONFIG_T::n_out],
          typename CONFIG_T::loss_t &loss, typename CONFIG_T::grad_t grad[CONFIG_T::n_out]) {
#pragma HLS INLINE
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::loss_t loss_t;
    typedef ap_fixed<64, 32, AP_RND, AP_SAT> wide_t;

    const wide_t hundred = wide_t(100);
    const wide_t floor = wide_t(1e-7);
    loss_t sum = 0;
    for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
#pragma HLS PIPELINE
        const wide_t y = wide_t(truth[i]);
        const wide_t diff = y - wide_t(pred[i]);
        const wide_t magnitude = y < 0 ? wide_t(-y) : y;
        const wide_t denominator = magnitude < floor ? floor : magnitude;
        const wide_t scale = wide_t(hundred / denominator); // 100 / max(|y|, 1e-7)
        grad[i] = diff > 0 ? grad_t(-scale) : (diff < 0 ? grad_t(scale) : grad_t(0));
        sum += loss_t((diff < 0 ? wide_t(-diff) : diff) * scale);
    }
    loss = sum;
}

} // namespace losses

#endif
