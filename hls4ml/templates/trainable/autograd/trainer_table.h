#ifndef AUTOGRAD_TRAINER_TABLE_H_
#define AUTOGRAD_TRAINER_TABLE_H_

// Progress table printed by the training test bench: one row per epoch. Host only (the test bench is not synthesized).

#include <iomanip>
#include <ostream>

namespace autograd {

inline void print_table_rule(std::ostream &os, char left, char mid, char right) {
    const int widths[5] = {10, 10, 12, 12, 8};
    os << left;
    for (int i = 0; i < 5; i++) {
        os << std::string(widths[i] + 2, '-') << (i < 4 ? mid : right);
    }
    os << std::endl;
}

inline void print_table_header(std::ostream &os) {
    print_table_rule(os, '.', '+', '.');
    os << "| " << std::left << std::setw(10) << "Epoch" << " | " << std::setw(10) << "Samples" << " | " << std::setw(12)
       << "Train loss" << " | " << std::setw(12) << "Heldout loss" << " | " << std::setw(8) << "Accuracy" << " |"
       << std::endl;
    print_table_rule(os, '+', '+', '+');
}

// A negative accuracy means "not available" (regression, or no held-out data); so does a negative held-out loss (no held-out
// data), as a loss is never negative.
inline void print_table_row(std::ostream &os, int epoch, int samples, double train_loss, double heldout_loss,
                            double accuracy) {
    os << "| " << std::left << std::setw(10) << epoch << " | " << std::setw(10) << samples << " | " << std::fixed
       << std::setprecision(6) << std::setw(12) << train_loss << " | ";
    if (heldout_loss < 0) {
        os << std::setw(12) << "n/a";
    } else {
        os << std::setw(12) << heldout_loss;
    }
    os << " | ";
    if (accuracy < 0) {
        os << std::setw(8) << "n/a";
    } else {
        os << std::setprecision(4) << std::setw(8) << accuracy;
    }
    os << " |" << std::endl;
}

inline void print_table_footer(std::ostream &os) { print_table_rule(os, '+', '+', '+'); }

} // namespace autograd

#endif
