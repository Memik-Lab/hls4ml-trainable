#ifndef AUTOGRAD_EMBEDDING_BACKPROP_H_
#define AUTOGRAD_EMBEDDING_BACKPROP_H_

// Backward pass of Embedding, io_parallel: the forward pass copies row data[j] of the table to output j, so the gradient of
// a row of the table is the sum of the gradients of the outputs that read it,
//
//   dtable[v][i] += g[j][i]   for every j with data[j] == v        (summed over the batch, in grad_accum_t)
//
// The indices are not differentiable: there is no gradient for the input of the layer, which has to be the model input.
// At the last sample of a batch (apply_update) the sums are averaged with a rounded shift by batch_log2, cleared and handed
// to the optimizer as the gradients of the "weights" (the table; see optimizer.h): a layer has no bias, so the optimizer is
// given one dummy element with a zero gradient, which stays at zero. Rows that no index of the batch read have a zero
// gradient and are still moved by a rule with memory (Adam's momentum), as Keras' dense update moves them. CONFIG_T is the
// training config struct of the layer: the forward config (n_in indices, n_out, vocab_size, embeddings_t) with n_weights
// (vocab_size n_out), n_bias and n_rows, grad_t, grad_accum_t, the flag trained, batch_log2 and rule_t. A frozen layer
// (trained = false) does nothing.

#include "autograd/fxp_utils.h"
#include "autograd/optimizer.h"
#include "autograd/types.h"

namespace nnet {

template <class CONFIG_T, class DATA_T, class HYPER_T>
void embedding_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in * CONFIG_T::n_out],
                        const DATA_T data_in[CONFIG_T::n_in],
                        typename CONFIG_T::embeddings_t table[CONFIG_T::vocab_size * CONFIG_T::n_out], bool apply_update,
                        const HYPER_T &hyper) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::embeddings_t table_t;
    if (!CONFIG_T::trained) {
        return;
    }

    static acc_t table_sum[CONFIG_T::vocab_size * CONFIG_T::n_out];
    for (int j = 0; j < (int)CONFIG_T::n_in; j++) {
        const int row = (int)data_in[j];
        for (int i = 0; i < (int)CONFIG_T::n_out; i++) {
            table_sum[row * CONFIG_T::n_out + i] += acc_t(grads_in[j * CONFIG_T::n_out + i]);
        }
    }

    if (apply_update) {
        static acc_t table_grad[CONFIG_T::vocab_size * CONFIG_T::n_out];
        static acc_t no_bias_grad[1]; // the layer has no bias: its zero gradient leaves the dummy element at zero
        static table_t no_bias[1];
        static autograd::Optimizer<typename CONFIG_T::rule_t, CONFIG_T> optimizer;
        for (int k = 0; k < (int)(CONFIG_T::vocab_size * CONFIG_T::n_out); k++) {
            table_grad[k] = autograd::rshift_round_sat(table_sum[k], CONFIG_T::batch_log2);
            table_sum[k] = 0;
        }
        optimizer.update(table, no_bias, table_grad, no_bias_grad, hyper);
    }
}

} // namespace nnet

#endif
