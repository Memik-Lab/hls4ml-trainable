#ifndef AUTOGRAD_WINDOW_H_
#define AUTOGRAD_WINDOW_H_

// Sliding windows over a flat (height, width, channel) tensor, shared by the convolution and pooling kernels.

namespace autograd {

// The input position read by tap `f` of output position `o` along one axis: o * stride + f - pad, or -1 where that tap lies
// in the padding (outside [0, size)).
inline int window_tap(int o, int stride, int f, int pad, int size) {
    const int i = o * stride + f - pad;
    return (i < 0 || i >= size) ? -1 : i;
}

} // namespace autograd

#endif
