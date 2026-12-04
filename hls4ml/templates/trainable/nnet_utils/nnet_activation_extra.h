#ifndef NNET_ACTIVATION_EXTRA_H_
#define NNET_ACTIVATION_EXTRA_H_

// Forward kernels of GELU and swish (SiLU), io_parallel and io_stream: hls4ml has neither (its converter turns Keras'
// Activation('gelu') and Activation('swish') into an Activation layer named 'gelu' and 'silu' and its Vivado backend then
// calls nnet::gelu and nnet::silu, which do not exist). They are tables, like hls4ml's sigmoid and tanh, over the range
// [-R, R) in table_size bins (R = 8 for GELU, 16 for swish, whose tail is longer); the value of a bin is the function at
// its centre. Outside the range both functions equal x or 0 to within 2e-6: x >= R returns x and x < -R returns 0.
//
// GELU is the exact one, 0.5 x (1 + erf(x / sqrt(2))) (Keras' approximate=False; the layer cannot tell approximate=True
// apart: the two differ by less than 5e-4); swish is x sigmoid(x). The derivative tables used by the backward kernels
// (autograd/gelu_backprop.h, autograd/silu_backprop.h) are built the same way from the same index function, so the forward
// value and the derivative of an element are read from the same bin.
//
// CONFIG_T is the activation config of hls4ml (n_in, table_size, table_t); table_size is a multiple of 2 R (32).

#include <cmath>

#include "ap_fixed.h"
#include "hls_stream.h"
#include "nnet_utils/nnet_common.h"
#include "nnet_utils/nnet_types.h"

namespace nnet {

namespace extra_activation {

struct Gelu {
    enum : int { range = 8 }; // the tables cover [-range, range)
    static double value(double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); }
    static double derivative(double x) {
        const double cdf = 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
        const double pdf = std::exp(-0.5 * x * x) / std::sqrt(2.0 * 3.14159265358979323846);
        return cdf + x * pdf;
    }
};

struct Silu {
    enum : int { range = 16 };
    static double value(double x) { return x / (1.0 + std::exp(-x)); }
    static double derivative(double x) {
        const double s = 1.0 / (1.0 + std::exp(-x));
        return s * (1.0 + x * (1.0 - s));
    }
};

// the bin of x in [-range, range): floor((x + range) table_size / (2 range)); a power-of-two table_size makes the scaling
// a shift, and the sum is positive, so the truncation of the conversion to int is the floor
template <class FUNCTION, class CONFIG_T, class data_T> inline int bin_of(const data_T &x) {
    static_assert(CONFIG_T::table_size % (2 * FUNCTION::range) == 0, "the table size is a multiple of twice the range");
    constexpr int per_unit = CONFIG_T::table_size / (2 * FUNCTION::range);
    int index = (int)(x * per_unit + (int)(CONFIG_T::table_size / 2));
    if (index < 0)
        index = 0;
    if (index > (int)CONFIG_T::table_size - 1)
        index = CONFIG_T::table_size - 1;
    return index;
}

template <class FUNCTION, bool DERIVATIVE, typename CONFIG_T>
void init_table(typename CONFIG_T::table_t table_out[CONFIG_T::table_size]) {
    for (int ii = 0; ii < (int)CONFIG_T::table_size; ii++) {
        const double centre = -FUNCTION::range + (ii + 0.5) * (2.0 * FUNCTION::range / CONFIG_T::table_size);
        table_out[ii] = DERIVATIVE ? FUNCTION::derivative(centre) : FUNCTION::value(centre);
    }
}

// one element: the table value inside the range, x above it, 0 below it (the derivative: 1 and 0)
template <class FUNCTION, bool DERIVATIVE, typename CONFIG_T, class data_T, class table_t>
inline table_t lookup(const data_T &x, const table_t table[CONFIG_T::table_size]) {
    if (x >= FUNCTION::range)
        return DERIVATIVE ? table_t(1) : table_t(x);
    if (x < -FUNCTION::range)
        return table_t(0);
    return table[bin_of<FUNCTION, CONFIG_T>(x)];
}

} // namespace extra_activation

template <class FUNCTION, class data_T, class res_T, typename CONFIG_T>
void table_activation(data_T data[CONFIG_T::n_in], res_T res[CONFIG_T::n_in]) {
#ifdef __HLS_SYN__
    bool initialized = false;
    typename CONFIG_T::table_t table[CONFIG_T::table_size];
#else
    static bool initialized = false;
    static typename CONFIG_T::table_t table[CONFIG_T::table_size];
#endif
    if (!initialized) {
        extra_activation::init_table<FUNCTION, false, CONFIG_T>(table);
        initialized = true;
    }
#pragma HLS PIPELINE
    for (int ii = 0; ii < (int)CONFIG_T::n_in; ii++) {
        res[ii] = (res_T)extra_activation::lookup<FUNCTION, false, CONFIG_T>(data[ii], table);
    }
}

template <class FUNCTION, class data_T, class res_T, typename CONFIG_T>
void table_activation(hls::stream<data_T> &data, hls::stream<res_T> &res) {
#ifdef __HLS_SYN__
    bool initialized = false;
    typename CONFIG_T::table_t table[CONFIG_T::table_size];
#else
    static bool initialized = false;
    static typename CONFIG_T::table_t table[CONFIG_T::table_size];
#endif
    if (!initialized) {
        extra_activation::init_table<FUNCTION, false, CONFIG_T>(table);
        initialized = true;
    }
ExtraActLoop:
    for (int i = 0; i < CONFIG_T::n_in / res_T::size; i++) {
#pragma HLS PIPELINE
        data_T in_data = data.read();
        res_T out_data;
        PRAGMA_DATA_PACK(out_data)
    ExtraActPackLoop:
        for (int j = 0; j < res_T::size; j++) {
#pragma HLS UNROLL
            out_data[j] = (typename res_T::value_type)extra_activation::lookup<FUNCTION, false, CONFIG_T>(in_data[j], table);
        }
        res.write(out_data);
    }
}

template <class data_T, class res_T, typename CONFIG_T> void gelu(data_T data[CONFIG_T::n_in], res_T res[CONFIG_T::n_in]) {
    table_activation<extra_activation::Gelu, data_T, res_T, CONFIG_T>(data, res);
}

template <class data_T, class res_T, typename CONFIG_T> void gelu(hls::stream<data_T> &data, hls::stream<res_T> &res) {
    table_activation<extra_activation::Gelu, data_T, res_T, CONFIG_T>(data, res);
}

template <class data_T, class res_T, typename CONFIG_T> void silu(data_T data[CONFIG_T::n_in], res_T res[CONFIG_T::n_in]) {
    table_activation<extra_activation::Silu, data_T, res_T, CONFIG_T>(data, res);
}

template <class data_T, class res_T, typename CONFIG_T> void silu(hls::stream<data_T> &data, hls::stream<res_T> &res) {
    table_activation<extra_activation::Silu, data_T, res_T, CONFIG_T>(data, res);
}

} // namespace nnet

#endif
