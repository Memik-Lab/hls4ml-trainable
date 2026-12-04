#ifndef AUTOGRAD_EMBEDDING_BACKPROP_STREAM_H_
#define AUTOGRAD_EMBEDDING_BACKPROP_STREAM_H_

// Backward pass of Embedding, io_stream: the twin of nnet::embedding_backpass (embedding_backprop.h) that reads the gradient
// of the output from a stream of packets (one packet of n_out per index; see stream_adapter.h). The saved input of the
// forward pass is a flat array (the writer reads the cloned stream into it). The work is the array kernel's, so the two io
// types agree bit for bit.

#include "autograd/embedding_backprop.h"
#include "autograd/stream_adapter.h"

namespace nnet {

template <class CONFIG_T, class GRAD_PKT, class DATA_T, class HYPER_T>
void embedding_backpass_stream(hls::stream<GRAD_PKT> &grads_in, const DATA_T data_in[CONFIG_T::n_in],
                               typename CONFIG_T::embeddings_t table[CONFIG_T::vocab_size * CONFIG_T::n_out],
                               bool apply_update, const HYPER_T &hyper) {
    static typename CONFIG_T::grad_t gradient[CONFIG_T::n_in * CONFIG_T::n_out];
    autograd::stream_to_array<CONFIG_T::n_in * CONFIG_T::n_out>(grads_in, gradient);
    embedding_backpass<CONFIG_T>(gradient, data_in, table, apply_update, hyper);
}

} // namespace nnet

#endif
