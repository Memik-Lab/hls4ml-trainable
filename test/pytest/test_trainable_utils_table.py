"""UTIL-TABLE: the progress table of the training test bench."""

from trainable_utils import run_cpp

SRC = """
#include <iostream>
#include "autograd/trainer_table.h"
int main() {
    autograd::print_table_header(std::cout);
    autograd::print_table_row(std::cout, 1, 128, 0.25, 0.5, 0.875);
    autograd::print_table_row(std::cout, 12, 1024, 1.5e-3, 12.0, -1.0);
    autograd::print_table_row(std::cout, 13, 1024, 1.5e-3, -1.0, -1.0);  // no held-out data
    autograd::print_table_footer(std::cout);
}
"""


WIDTHS = (10, 10, 12, 12, 8)


def _row(*cells):
    return '| ' + ' | '.join(str(c).ljust(w) for c, w in zip(cells, WIDTHS)) + ' |'


def _rule(left, mid, right):
    return left + mid.join('-' * (w + 2) for w in WIDTHS) + right


def test_table_layout(tmp_path):
    lines = run_cpp(tmp_path, SRC).splitlines()
    assert lines == [
        _rule('.', '+', '.'),
        _row('Epoch', 'Samples', 'Train loss', 'Heldout loss', 'Accuracy'),
        _rule('+', '+', '+'),
        _row(1, 128, '0.250000', '0.500000', '0.8750'),
        _row(12, 1024, '0.001500', '12.000000', 'n/a'),
        _row(13, 1024, '0.001500', 'n/a', 'n/a'),
        _rule('+', '+', '+'),
    ]
