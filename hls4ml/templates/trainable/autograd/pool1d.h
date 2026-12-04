#ifndef AUTOGRAD_POOL1D_H_
#define AUTOGRAD_POOL1D_H_

// The pooling configs of a sequence (hls4ml's pooling1d config: n_in, n_out, n_filt, pool_width, stride_width, pad_left,
// count_pad) as the configs of an image one row high, so that the 1D backward kernels are the 2D kernels on that config: the
// same arithmetic, hence the same tie rule, the same rounding and, in io_stream, the same stream twin.

namespace nnet {

namespace pool1d_detail {

template <class CONFIG_T> struct as_pool2d : CONFIG_T {
    static const unsigned in_height = 1;
    static const unsigned in_width = CONFIG_T::n_in;
    static const unsigned out_height = 1;
    static const unsigned out_width = CONFIG_T::n_out;
    static const unsigned pool_height = 1;
    static const unsigned stride_height = 1;
    static const unsigned pad_top = 0;
};

// global pooling: the whole sequence is one window
template <class CONFIG_T> struct as_global_pool2d : CONFIG_T {
    static const unsigned in_height = 1;
    static const unsigned in_width = CONFIG_T::n_in;
};

} // namespace pool1d_detail

} // namespace nnet

#endif
