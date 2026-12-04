#ifndef AUTOGRAD_STOCK_TABLE_BACKPROP_H_
#define AUTOGRAD_STOCK_TABLE_BACKPROP_H_

// Backward pass of softplus and softsign, io_parallel: the gradient is multiplied by the derivative of the activation at the
// pre-activation (the input of the layer in the forward pass of this sample, saved by the top function),
//
//   dL/dx[i] = g[i] f'(x[i])        softplus: f' = sigmoid(x)        softsign: f' = 1 / (1 + |x|)^2
//
// with f' read from a table over the bins of hls4ml's forward table (nnet_activation.h): the forward reads entry
// int(x table_size / 16) + table_size / 2 of a table of f over [-8, 8), clamped to the table, which is the expression used
// here, so the type arithmetic is the forward's. The value of a bin is the derivative at the centre of the inputs that read
// it (above zero the bin holds [x_k, x_k + h), below zero (x_k - h, x_k], and the bin of 0 holds (-h, h): the forward
// truncates toward zero); beyond the range the derivative is that of the last bin, as the forward's is clamped to its last
// entry. CONFIG_T names n_in, table_size and table_t (the layer's activation config) and the types grad_t, grad_accum_t (the
// product is formed there) and in_grad_t (of dL/dx; the layer below).

#include <ap_fixed.h>
#include <cmath>

namespace nnet {

namespace stock_table {

struct Softplus {
    static double derivative(double x) { return 1.0 / (1.0 + std::exp(-x)); }
};

struct Softsign {
    static double derivative(double x) {
        const double d = 1.0 + std::fabs(x);
        return 1.0 / (d * d);
    }
};

// the entry that hls4ml's softplus and softsign read for x
template <class CONFIG_T, class data_T> inline int bin_of(const data_T &x) {
    int data_round = x * CONFIG_T::table_size / 16;
    int index = data_round + 8 * CONFIG_T::table_size / 16;
    if (index < 0)
        index = 0;
    if (index > (int)CONFIG_T::table_size - 1)
        index = CONFIG_T::table_size - 1;
    return index;
}

template <class FUNCTION, class CONFIG_T> void init_table(typename CONFIG_T::table_t table_out[CONFIG_T::table_size]) {
    const int half = CONFIG_T::table_size / 2;
    const double h = 16.0 / CONFIG_T::table_size;
    for (int k = 0; k < (int)CONFIG_T::table_size; k++) {
        const double edge = (k - half) * h; // the input that the forward's table entry k was computed at
        const double centre = k > half ? edge + h / 2 : (k < half ? edge - h / 2 : 0.0);
        table_out[k] = FUNCTION::derivative(centre);
    }
}

} // namespace stock_table

template <class FUNCTION, class CONFIG_T, class DATA_T>
void stock_table_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                          typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in],
                          const DATA_T pre_activation[CONFIG_T::n_in]) {
    typedef typename CONFIG_T::grad_accum_t acc_t;
    typedef typename CONFIG_T::in_grad_t out_t;
#ifdef __HLS_SYN__
    bool initialized = false;
    typename CONFIG_T::table_t table[CONFIG_T::table_size];
#else
    static bool initialized = false;
    static typename CONFIG_T::table_t table[CONFIG_T::table_size];
#endif
    if (!initialized) {
        stock_table::init_table<FUNCTION, CONFIG_T>(table);
        initialized = true;
    }
    for (int i = 0; i < (int)CONFIG_T::n_in; i++) {
        const typename CONFIG_T::table_t slope = table[stock_table::bin_of<CONFIG_T>(pre_activation[i])];
        grads_out[i] = out_t(acc_t(grads_in[i]) * acc_t(slope));
    }
}

template <class CONFIG_T, class DATA_T>
void softplus_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                       typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in]) {
    stock_table_backpass<stock_table::Softplus, CONFIG_T>(grads_in, grads_out, pre_activation);
}

template <class CONFIG_T, class DATA_T>
void softsign_backpass(const typename CONFIG_T::grad_t grads_in[CONFIG_T::n_in],
                       typename CONFIG_T::in_grad_t grads_out[CONFIG_T::n_in], const DATA_T pre_activation[CONFIG_T::n_in]) {
    stock_table_backpass<stock_table::Softsign, CONFIG_T>(grads_in, grads_out, pre_activation);
}

} // namespace nnet

#endif
