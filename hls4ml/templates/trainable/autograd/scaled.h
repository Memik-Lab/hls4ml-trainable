#ifndef AUTOGRAD_SCALED_H_
#define AUTOGRAD_SCALED_H_

#include <cmath>

// The quantizers of QKeras that have a scale (alpha 'auto_po2' or 'auto'; docs/trainable/QUANTIZED-TRAINING.md, section 5).
//
// QKeras computes the scale of every output channel from the current full-precision weights at each forward pass and takes
// it as a constant in the backward pass: the gradient of the weights is the plain straight-through one. hls4ml splits such a
// layer in the layer, whose array holds the levels (the quantized weight divided by the scale), and an ApplyAlpha layer that
// multiplies by the scale. The hidden copy of the levels array holds the full-precision weights; after every update
// scaled_refresh computes the scale of each channel from them and the levels the scale gives, as QKeras does (in double: QKeras
// computes in float32, so a scale whose logarithm lies within 1e-6 of a half-integer may differ).
//
// S describes the quantizer (the writer generates one per array):
//   kind                 0 quantized_bits, 1 binary, 2 ternary
//   po2                  alpha 'auto_po2' (the scale is a power of two) or 'auto'
//   bits, integer        quantized_bits: the format, integer bits not counting the sign
//   unrolls              ternary: the rounds of the library
//   size, channels       the elements of the array and its output channels
//   transposed           the array has the channels first (the Resource strategy), else last
//   lowest, highest      the exponents of the powers of two the reported scale can take (po2 only)

namespace autograd {

namespace scaled_detail {

constexpr double epsilon = 1e-7; // keras.backend.epsilon()

template <class S> inline int channel_of(int k) {
    return S::transposed ? k / (S::size / S::channels) : k % S::channels;
}

inline double sign_of(double x) { return x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0); }

// the exponent of the reported scale is the one of the scale the algorithm works with plus the bits of the levels
// (quantized_bits works with x / 2^integer and reports the scale times 2^(bits - 1))
template <class S> constexpr double exponent_offset() { return S::kind == 0 ? (double)(S::bits - 1) : 0.0; }

// the nearest power of two (of the logarithm: ties to even, as numpy and TensorFlow round) inside the range
template <class S> inline double power_of_two(double scale, bool &clipped) {
    double exponent = std::nearbyint(std::log(scale + epsilon) / std::log(2.0));
    const double low = S::lowest - exponent_offset<S>(), high = S::highest - exponent_offset<S>();
    if (exponent < low) {
        exponent = low;
        clipped = true;
    } else if (exponent > high) {
        exponent = high;
        clipped = true;
    }
    return std::pow(2.0, exponent);
}

// the least-squares scale of the quantized values q for the values x of a channel: mean(x q) / (mean(q q) + epsilon)
template <class S> inline double least_squares(double sum_xq, double sum_qq, int count, bool &clipped) {
    const double scale = (sum_xq / count) / ((sum_qq / count) + epsilon);
    return S::po2 ? power_of_two<S>(scale, clipped) : scale;
}

} // namespace scaled_detail

// Computes, from the full-precision weights, the scale of each channel (reported in the units of the weights, as hls4ml's
// ApplyAlpha layer holds it) and the level of each element (what the array of the layer holds), and returns the number of
// channels whose scale was clipped to the range. H is the type of the hidden values.
template <class S, class H> int scaled_refresh(const H *hidden, double *levels, double *scales) {
    using namespace scaled_detail;
    const int n = S::size, channels = S::channels;
    static double x[S::size];
    static double scale[S::channels], peak[S::channels], sum_xq[S::channels], sum_qq[S::channels];
    static int count[S::channels];
    static double q[S::size];
    bool clipped[S::channels];

    // quantized_bits scales x by 2^-integer first and reports the scale times 2^(bits - 1) (QKeras: m_i and m)
    const double m_i = S::kind == 0 ? std::pow(2.0, S::integer) : 1.0;
    const double m = S::kind == 0 ? std::pow(2.0, S::bits - 1) : 1.0;
    const double top = S::kind == 0 ? std::pow(2.0, S::bits - 1) - 1.0 : 1.0; // levels / 2

    for (int c = 0; c < channels; c++) {
        peak[c] = 0;
        count[c] = 0;
        clipped[c] = false;
    }
    for (int k = 0; k < n; k++) {
        const int c = channel_of<S>(k);
        x[k] = (double)hidden[k] / m_i;
        peak[c] = std::fmax(peak[c], std::fabs(x[k]));
        count[c]++;
    }

    // the quantized values of the elements for the scales as they are now
    auto quantize = [&](int k, double s, double &out) {
        const double v = std::floor(std::fabs(x[k]) / s + 0.5);
        out = sign_of(x[k]) * (v < top ? v : top);
    };
    auto rescale = [&]() {
        for (int c = 0; c < channels; c++) {
            sum_xq[c] = 0;
            sum_qq[c] = 0;
        }
        for (int k = 0; k < n; k++) {
            const int c = channel_of<S>(k);
            sum_xq[c] += x[k] * q[k];
            sum_qq[c] += q[k] * q[k];
        }
        for (int c = 0; c < channels; c++) {
            scale[c] = least_squares<S>(sum_xq[c], sum_qq[c], count[c], clipped[c]);
        }
    };

    if (S::kind == 0) {
        for (int c = 0; c < channels; c++) {
            const double s = peak[c] * 2.0 / (2.0 * top);
            scale[c] = S::po2 ? power_of_two<S>(s, clipped[c]) : s;
        }
        if (S::po2) {
            for (int round = 0; round < 5; round++) {
                for (int k = 0; k < n; k++) {
                    quantize(k, scale[channel_of<S>(k)], q[k]);
                }
                rescale();
            }
        }
        for (int k = 0; k < n; k++) {
            quantize(k, scale[channel_of<S>(k)], q[k]);
            levels[k] = m_i * q[k] / m;
        }
        for (int c = 0; c < channels; c++) {
            scales[c] = scale[c] * m;
        }
    } else if (S::kind == 1) {
        for (int k = 0; k < n; k++) {
            q[k] = x[k] >= 0 ? 1.0 : -1.0;
            levels[k] = q[k];
        }
        rescale();
        for (int c = 0; c < channels; c++) {
            scales[c] = scale[c];
        }
    } else {
        for (int c = 0; c < channels; c++) {
            const double s = peak[c] * 2.0 / 3.0;
            scale[c] = S::po2 ? power_of_two<S>(s, clipped[c]) : s;
        }
        for (int round = 0; round < S::unrolls; round++) {
            for (int k = 0; k < n; k++) {
                const double s = scale[channel_of<S>(k)];
                const double v = s * std::nearbyint(x[k] / s);
                q[k] = std::fabs(v) >= s / 2.0 ? sign_of(x[k]) : 0.0;
            }
            rescale();
        }
        for (int k = 0; k < n; k++) {
            levels[k] = q[k];
        }
        for (int c = 0; c < channels; c++) {
            scales[c] = scale[c];
        }
    }
    int number_clipped = 0;
    for (int c = 0; c < channels; c++) {
        number_clipped += clipped[c] ? 1 : 0;
    }
    return number_clipped;
}

} // namespace autograd

#endif
