#ifndef AUTOGRAD_OPTIMIZER_H_
#define AUTOGRAD_OPTIMIZER_H_

// The one call that every backward kernel uses to update the parameters of its layer.
//
//   static autograd::Optimizer<autograd::Sgd, CONFIG_T> optimizer;   // the state of the rule lives in the Optimizer
//   optimizer.update(weights, bias, grad_weights, grad_bias, hyper); // once per batch, with the batch-averaged gradients
//
// A rule (SGD, Adam, ...) is a struct with a nested template State<CONFIG_T> (its buffers, sized by the layer's config) and
// a static update(state, step, weights, bias, grad_weights, grad_bias, hyper). The weights are in the layer's own storage
// order (see types.h) and the gradients are in the same order. After the rule has updated all parameters, the Optimizer
// calls the post-update hook once for every output row; the default hook does nothing. A projection of the rows (kappa)
// would be a hook.
//
// A config may name a hidden copy for its weights (weight_copy_t) or its bias (bias_copy_t), as a quantized layer does (see
// quantized.h): the rule then updates the copy, and the array that was passed is refreshed from it before the hook.

#include "autograd/types.h"

namespace autograd {

// no hidden copy: the rule updates the array itself
struct Direct {
    template <class T> static T *target(T *values) { return values; }
    template <class G> static const G *gradient(const G *grad) { return grad; }
    template <class T> static void finish(T *, int) {}
};

template <class CONFIG_T, class = void> struct weight_copy_of {
    typedef Direct type;
};
template <class CONFIG_T> struct weight_copy_of<CONFIG_T, typename make_void<typename CONFIG_T::weight_copy_t>::type> {
    typedef typename CONFIG_T::weight_copy_t type;
};
template <class CONFIG_T, class = void> struct bias_copy_of {
    typedef Direct type;
};
template <class CONFIG_T> struct bias_copy_of<CONFIG_T, typename make_void<typename CONFIG_T::bias_copy_t>::type> {
    typedef typename CONFIG_T::bias_copy_t type;
};

// Hyper-parameters, held in the type derived from the configuration (opt_scalar_t). The learning rate can change at run
// time.
template <class SCALAR_T> struct Hyper {
    SCALAR_T learning_rate;
    SCALAR_T beta_1;
    SCALAR_T beta_2;
    SCALAR_T epsilon;
    SCALAR_T momentum;
    SCALAR_T rho;
    SCALAR_T initial_accumulator; // Adagrad's starting value of the accumulator
};

// Post-update hook of an output row j: row(j, weights, bias) after the rule has run. The default hook is empty.
struct NoPostUpdateHook {
    template <class CONFIG_T, class W, class B> static void row(int, W *, B *) {}
};

template <class RULE, class CONFIG_T, class HOOK = NoPostUpdateHook> struct Optimizer {
    typename RULE::template State<CONFIG_T> state;
    int step = 0; // number of updates so far; rules use it for bias correction

    template <class W, class B, class GW, class GB, class SCALAR_T>
    void update(W *weights, B *bias, const GW *grad_weights, const GB *grad_bias, const Hyper<SCALAR_T> &hyper) {
        ++step;
        typedef typename weight_copy_of<CONFIG_T>::type weight_copy;
        typedef typename bias_copy_of<CONFIG_T>::type bias_copy;
        RULE::template update<CONFIG_T>(state, step, weight_copy::target(weights), bias_copy::target(bias),
                                        weight_copy::gradient(grad_weights), bias_copy::gradient(grad_bias), hyper);
        weight_copy::finish(weights, n_weights_of<CONFIG_T>::value);
        bias_copy::finish(bias, n_bias_of<CONFIG_T>::value);
        for (int j = 0; j < n_rows_of<CONFIG_T>::value; j++) {
            HOOK::template row<CONFIG_T>(j, weights, bias);
        }
    }
};

} // namespace autograd

#endif
