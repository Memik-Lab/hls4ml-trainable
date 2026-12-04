#ifndef AUTOGRAD_LOG_UTILS_H_
#define AUTOGRAD_LOG_UTILS_H_

// Per-layer dumps of the training kernels: LOG_VEC, LOG_MAT, LOG_SCALAR and LOG_TEXT write <dir>/<name>.log (text, one value
// or row per line). They compile to nothing under __SYNTHESIS__ and when TRAINABLE_NO_LOG is defined; they never change a
// result.

#if !defined(__SYNTHESIS__) && !defined(TRAINABLE_NO_LOG)

#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>

namespace autograd {

inline void make_directories(const std::string &path) {
    for (size_t pos = path.find('/', 1); pos != std::string::npos; pos = path.find('/', pos + 1)) {
        mkdir(path.substr(0, pos).c_str(), 0777);
    }
    mkdir(path.c_str(), 0777);
}

inline std::ofstream open_log(const std::string &dir, const std::string &name, bool append) {
    make_directories(dir);
    return std::ofstream(dir + "/" + name + ".log", append ? std::ios::app : std::ios::trunc);
}

template <typename T> void log_vec(const std::string &dir, const std::string &name, const T *values, int n, bool append) {
    std::ofstream out = open_log(dir, name, append);
    out.precision(17);
    for (int i = 0; i < n; i++) {
        out << static_cast<double>(values[i]) << "\n";
    }
}

template <typename T>
void log_mat(const std::string &dir, const std::string &name, const T *values, int rows, int cols, bool append) {
    std::ofstream out = open_log(dir, name, append);
    out.precision(17);
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            out << (c ? " " : "") << static_cast<double>(values[r * cols + c]);
        }
        out << "\n";
    }
}

template <typename T> void log_scalar(const std::string &dir, const std::string &name, const T &value, bool append) {
    std::ofstream out = open_log(dir, name, append);
    out.precision(17);
    out << static_cast<double>(value) << "\n";
}

inline void log_text(const std::string &dir, const std::string &name, const std::string &text, bool append) {
    std::ofstream out = open_log(dir, name, append);
    out << text << "\n";
}

} // namespace autograd

#define LOG_VEC(dir, name, ptr, n, append) autograd::log_vec((dir), (name), (ptr), (n), (append))
#define LOG_MAT(dir, name, ptr, rows, cols, append) autograd::log_mat((dir), (name), (ptr), (rows), (cols), (append))
#define LOG_SCALAR(dir, name, value, append) autograd::log_scalar((dir), (name), (value), (append))
#define LOG_TEXT(dir, name, text, append) autograd::log_text((dir), (name), (text), (append))

#else

#define LOG_VEC(dir, name, ptr, n, append)                                                                                  \
    do {                                                                                                                    \
    } while (0)
#define LOG_MAT(dir, name, ptr, rows, cols, append)                                                                         \
    do {                                                                                                                    \
    } while (0)
#define LOG_SCALAR(dir, name, value, append)                                                                                \
    do {                                                                                                                    \
    } while (0)
#define LOG_TEXT(dir, name, text, append)                                                                                   \
    do {                                                                                                                    \
    } while (0)

#endif

#endif
