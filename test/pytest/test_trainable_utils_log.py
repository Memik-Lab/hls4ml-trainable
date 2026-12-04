"""UTIL-LOG: per-layer dumps of the training kernels, with a switch that removes them without changing results."""

from trainable_utils import run_cpp

SRC = """
#include <cstdio>
#include "ap_fixed.h"
#include "autograd/log_utils.h"

int main() {
    ap_fixed<16, 6> v[3] = {1.5, -0.25, 3.0};
    LOG_VEC("logs", "vec", v, 3, false);
    LOG_VEC("logs", "vec", v, 3, true);
    LOG_SCALAR("logs", "loss", 0.5, false);
    LOG_TEXT("logs", "note", "hello", false);
    double acc = 0;
    for (int i = 0; i < 3; i++) acc += (double)v[i];
    printf("%.4f\\n", acc);
}
"""


def test_dumps_are_written(tmp_path):
    assert float(run_cpp(tmp_path, SRC)) == 4.25
    assert (tmp_path / 'logs' / 'vec.log').read_text().split() == ['1.5', '-0.25', '3', '1.5', '-0.25', '3']
    assert (tmp_path / 'logs' / 'loss.log').read_text().split() == ['0.5']
    assert (tmp_path / 'logs' / 'note.log').read_text().strip() == 'hello'


def test_no_log_switch_writes_nothing_and_keeps_results(tmp_path):
    assert float(run_cpp(tmp_path, SRC, flags=['-DTRAINABLE_NO_LOG'])) == 4.25
    assert not (tmp_path / 'logs').exists()
