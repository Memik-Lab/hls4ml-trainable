#ifndef AUTOGRAD_TYPES_H_
#define AUTOGRAD_TYPES_H_

// Element-type and weight-layout traits shared by the training kernels.
//
// scalar_of: in an io_parallel design the gradient and data types of a layer config are plain fixed-point types; in an
// io_stream design they are nnet::array packets whose elements are ::value_type. The kernels are written for arrays of
// scalar_of<T>::type.
//
// Weight layout: hls4ml stores Dense weights as (n_in, n_out) (Latency strategy, "keras order"); the Resource strategy
// transposes them to (n_out, n_in) and marks the layer with the attribute weights_transposed. Every weight-shaped buffer
// (gradient accumulators, optimizer state, dumps) keeps the weights' own storage order, so element k of W is updated with
// element k of dW. A config without the member is in keras order.

#include <ap_int.h>

namespace autograd {

// The value of a stored weight. A weight of one bit (hls4ml's xnor type, ap_uint<1>) stores 0 for -1 and 1 for +1; any other
// type stores its value.
template <class T> struct WeightValue {
    static const T &of(const T &weight) { return weight; }
};
template <> struct WeightValue<ap_uint<1>> {
    static int of(const ap_uint<1> &weight) { return weight ? 1 : -1; }
};

template <class... Ts> struct make_void {
    typedef void type;
};

template <class T, class = void> struct scalar_of {
    typedef T type;
};

template <class T> struct scalar_of<T, typename make_void<typename T::value_type>::type> {
    typedef typename T::value_type type;
};

template <typename CONFIG_T, typename = void> struct weights_transposed_of {
    static const bool value = false;
};

template <typename CONFIG_T>
struct weights_transposed_of<CONFIG_T, typename make_void<decltype(CONFIG_T::weights_transposed)>::type> {
    static const bool value = CONFIG_T::weights_transposed;
};

// The number of weights and of biases of a layer, for the update rules: n_in * n_out and n_out unless the config says
// otherwise (n_weights, n_bias), as a convolution or a normalization layer does.
template <typename CONFIG_T, typename = void> struct n_weights_of {
    static const int value = CONFIG_T::n_in * CONFIG_T::n_out;
};
template <typename CONFIG_T> struct n_weights_of<CONFIG_T, typename make_void<decltype(CONFIG_T::n_weights)>::type> {
    static const int value = CONFIG_T::n_weights;
};
template <typename CONFIG_T, typename = void> struct n_bias_of {
    static const int value = CONFIG_T::n_out;
};
template <typename CONFIG_T> struct n_bias_of<CONFIG_T, typename make_void<decltype(CONFIG_T::n_bias)>::type> {
    static const int value = CONFIG_T::n_bias;
};

// Whether the layer has a bias to train: true unless the config says has_bias = false. hls4ml gives a layer without a bias
// (use_bias=False) a bias of zeros in a one-bit unsigned type: its gradient is not formed, so the update leaves it at zero.
template <typename CONFIG_T, typename = void> struct has_bias_of {
    static const bool value = true;
};
template <typename CONFIG_T> struct has_bias_of<CONFIG_T, typename make_void<decltype(CONFIG_T::has_bias)>::type> {
    static const bool value = CONFIG_T::has_bias;
};

// Whether the scale of a normalization layer is trained: true unless the config says train_scale = false. The scale of the
// ApplyAlpha layer of a QKeras quantizer with a scale is a constant of the step (quantized.h, scaled.h writes it).
template <typename CONFIG_T, typename = void> struct train_scale_of {
    static const bool value = true;
};
template <typename CONFIG_T> struct train_scale_of<CONFIG_T, typename make_void<decltype(CONFIG_T::train_scale)>::type> {
    static const bool value = CONFIG_T::train_scale;
};

// The number of output rows a post-update hook sees (see optimizer.h): n_out unless the config says n_rows (a convolution
// has n_filt, a normalization layer one per channel).
template <typename CONFIG_T, typename = void> struct n_rows_of {
    static const int value = CONFIG_T::n_out;
};
template <typename CONFIG_T> struct n_rows_of<CONFIG_T, typename make_void<decltype(CONFIG_T::n_rows)>::type> {
    static const int value = CONFIG_T::n_rows;
};

// Flat index of the weight from input i to output j of an N_IN x N_OUT matrix.
template <bool TRANSPOSED, int N_IN, int N_OUT> inline int mat_idx(int i, int j) {
    return TRANSPOSED ? j * N_IN + i : i * N_OUT + j;
}

template <typename CONFIG_T, int N_IN, int N_OUT> inline int mat_index(int i, int j) {
    return mat_idx<weights_transposed_of<CONFIG_T>::value, N_IN, N_OUT>(i, j);
}

// Whether the weights are read and written one a cycle (serial_weights = true): a Dense layer of the Resource strategy,
// whose weights are in one memory (nnet_utils/nnet_dense_resource_ram.h).
template <typename CONFIG_T, typename = void> struct serial_weights_of {
    static const bool value = false;
};
template <typename CONFIG_T>
struct serial_weights_of<CONFIG_T, typename make_void<decltype(CONFIG_T::serial_weights)>::type> {
    static const bool value = CONFIG_T::serial_weights;
};

} // namespace autograd

#endif
