#ifndef AUTOGRAD_BIDIRECTIONAL_BACKPROP_H_
#define AUTOGRAD_BIDIRECTIONAL_BACKPROP_H_

// Backward pass of a Bidirectional layer of two GRU or two LSTM cells with the outputs concatenated, io_parallel. The layer
// runs its forward cell over the sequence and its backward cell over the sequence in reverse order
// (nnet::bidirectional_stack), and the output of step t is [h_forward(t) | h_backward(t)], the backward state put back into
// the original order. So the layer is two recurrent layers, and its backward pass is the backward pass of each, one on the
// sequence and one on the reversed sequence (the kernels of gru_backprop.h and lstm_backprop.h, which run upstream's own
// cell again and go back through time):
//
//   forward cell:   input x,            output gradient g[t][0:H]       (the last step only when n_sequence_out = 1)
//   backward cell:  input x[T-1-t],     output gradient g[T-1-t][H:2H]  (the state after all the steps when n_sequence_out =
//   1) dL/dx[t] = dx_forward[t] + dx_backward[T-1-t]                        (the two sums converted once)
//
// Each cell updates its own four parameter arrays (a kernel, a recurrent kernel and two biases) at the end of a batch.
// CONFIG_T is the training config struct of the layer: upstream's bidirectional config (n_sequence, n_sequence_out, n_in,
// n_out) with two nested configs of the cells, forward_t and backward_t, each upstream's config of the cell (FORWARD_CONFIG,
// BACKWARD_CONFIG with the training members the kernels read: state_t, grad_t, grad_accum_t, rule_t, the flags, batch_log2)
// and cell_kind, 0 for a GRU and 1 for an LSTM. The latency strategy only.

#include "autograd/gru_backprop.h"
#include "autograd/lstm_backprop.h"

namespace nnet {

namespace bidirectional_backprop_detail {

template <int KIND> struct cell;

template <> struct cell<0> {
    template <class C, class OUT_T, class DATA_T, class HYPER_T, class W_T, class WR_T, class B_T, class BR_T>
    static void run(const typename C::grad_t *g, OUT_T *dx, const DATA_T *x, W_T *w, WR_T *wr, B_T *b, BR_T *br, bool update,
                    const HYPER_T &hyper) {
        gru_backpass<C>(g, dx, x, w, wr, b, br, update, hyper);
    }
};

template <> struct cell<1> {
    template <class C, class OUT_T, class DATA_T, class HYPER_T, class W_T, class WR_T, class B_T, class BR_T>
    static void run(const typename C::grad_t *g, OUT_T *dx, const DATA_T *x, W_T *w, WR_T *wr, B_T *b, BR_T *br, bool update,
                    const HYPER_T &hyper) {
        lstm_backpass<C>(g, dx, x, w, wr, b, br, update, hyper);
    }
};

} // namespace bidirectional_backprop_detail

template <class CONFIG_T, class IN_GRAD_T, class DATA_T, class HYPER_T, class W_T, class WR_T, class B_T, class BR_T,
          class WB_T, class WRB_T, class BB_T, class BRB_T>
void bidirectional_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_sequence_out * CONFIG_T::n_out],
                            IN_GRAD_T grads_out[CONFIG_T::n_sequence * CONFIG_T::n_in],
                            const DATA_T data_in[CONFIG_T::n_sequence * CONFIG_T::n_in], W_T w[], WR_T wr[], B_T b[],
                            BR_T br[], WB_T w_back[], WRB_T wr_back[], BB_T b_back[], BRB_T br_back[], bool apply_update,
                            const HYPER_T &hyper) {
    typedef typename CONFIG_T::forward_t forward_t;
    typedef typename CONFIG_T::backward_t backward_t;
    typedef typename CONFIG_T::grad_t grad_t;
    typedef typename CONFIG_T::grad_accum_t acc_t;
    constexpr int T = CONFIG_T::n_sequence;
    constexpr int T_OUT = CONFIG_T::n_sequence_out;
    constexpr int F = CONFIG_T::n_in;
    constexpr int HF = forward_t::n_state;
    constexpr int HB = backward_t::n_state;
    constexpr int H = HF + HB;

    // the gradient of the output for each cell, and the sequence in reverse order for the backward one
    static typename forward_t::grad_t g_forward[T_OUT * HF];
    static typename backward_t::grad_t g_backward[T_OUT * HB];
    static DATA_T x_reversed[T * F];
    for (int t = 0; t < T_OUT; t++) {
        for (int u = 0; u < HF; u++) {
            g_forward[t * HF + u] = grads_in[t * H + u];
        }
        // the backward cell's step t' = t when only the last state counts, else it is the step T - 1 - t' of the output
        const int source = T_OUT > 1 ? T - 1 - t : 0;
        for (int u = 0; u < HB; u++) {
            g_backward[t * HB + u] = grads_in[source * H + HF + u];
        }
    }
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < F; i++) {
            x_reversed[t * F + i] = data_in[(T - 1 - t) * F + i];
        }
    }

    static acc_t dx_forward[T * F], dx_backward[T * F];
    bidirectional_backprop_detail::cell<CONFIG_T::forward_kind>::template run<forward_t>(g_forward, dx_forward, data_in, w,
                                                                                         wr, b, br, apply_update, hyper);
    bidirectional_backprop_detail::cell<CONFIG_T::backward_kind>::template run<backward_t>(
        g_backward, dx_backward, x_reversed, w_back, wr_back, b_back, br_back, apply_update, hyper);

    if (CONFIG_T::needs_input_grad) {
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < F; i++) {
                grads_out[t * F + i] = IN_GRAD_T(acc_t(dx_forward[t * F + i] + dx_backward[(T - 1 - t) * F + i]));
            }
        }
    }
}

} // namespace nnet

#endif
