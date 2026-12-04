"""VITIS (cross-check): the host g++ csim of a Vitis-backend project against the csim of the real Vitis HLS, bit for bit.

Skipped when ``vitis-run`` is not on PATH (the suite does not depend on the tool); select with ``-m vitis_csim``. The same
project, the same data and the same arguments are run by the host csim (the test bench built with the compiler of the
environment) and by ``vitis-run``'s csim (the test bench compiled by the tool with the compiler it reports), and every file
of the two outputs (initial, per-epoch and final weights, losses, sample order, held-out numbers) must be byte-identical;
the vendor's weights must also equal Keras at the wide tier. Any difference is a finding: no tolerance is widened here.
"""

import json
import shutil
import time

import keras
import numpy as np
import pytest
from test_trainable_integration_m4 import LEARNING_RATE as RESIDUAL_RATE
from test_trainable_integration_m4 import _images
from test_trainable_integration_m4 import _model as _residual_model
from test_trainable_integration_m5 import LEARNING_RATE as DEPTHWISE_RATE
from test_trainable_integration_m5 import _model as _depthwise_model
from test_trainable_vitis import _data, _mlp
from trainable_harness import Bench
from trainable_oracle import TIERS, closeness
from trainable_references import fold_batch_normalization
from trainable_utils import compiler
from trainable_vitis_csim import differing_files, vendor_csim, vitis_run

from hls4ml.trainable import build

pytestmark = [
    pytest.mark.vitis_csim,
    pytest.mark.skipif(vitis_run() is None, reason='vitis-run is not on PATH: no vendor csim'),
]

ARGUMENTS = {'epochs': 4, 'seed': 3}


def _mlp_bench(root, io_type):
    keras.utils.set_random_seed(8)
    x, y = _data(np.random.default_rng(8), 16, 4, 2)
    return Bench(root, _mlp(), x, y, {'name': 'SGD', 'learning_rate': 2**-4}, batch_size=4, io_type=io_type, backend='Vitis')


def _images_bench(root, io_type, model_factory, rate, seed, fold_seed):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = _images(rng, 24)
    heldout = _images(rng, 12)
    model = model_factory()
    reference = fold_batch_normalization(model, seed=fold_seed, dtype='float64')
    return Bench(
        root,
        model,
        x,
        y,
        {'name': 'SGD', 'learning_rate': rate},
        batch_size=4,
        heldout=heldout,
        io_type=io_type,
        reference=reference,
        backend='Vitis',
    )


NETWORKS = {
    'dense': _mlp_bench,
    'residual': lambda root, io_type: _images_bench(root, io_type, _residual_model, RESIDUAL_RATE, 11, 4),
    'depthwise': lambda root, io_type: _images_bench(root, io_type, _depthwise_model, DEPTHWISE_RATE, 13, 5),
}


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('network', sorted(NETWORKS))
def test_the_vendor_csim_equals_the_host_csim_bit_for_bit_and_keras(tmp_path, network, io_type):
    compiler()
    bench = NETWORKS[network](tmp_path, io_type)

    # host: compile the test bench again (timed) and run it (timed)
    started = time.time()
    build.build(bench.project, exe='timed_train')
    host_build = time.time() - started
    started = time.time()
    _, host_out = bench.run('host', **ARGUMENTS)
    host_run = time.time() - started

    vendor = vendor_csim(bench.project, tmp_path / 'vendor', **ARGUMENTS)
    assert vendor['compiler'] is not None

    different, compared = differing_files(host_out, tmp_path / 'vendor')
    assert compared > 0 and different == [], different  # a difference is a finding: report it, do not widen a tolerance

    history = bench.oracle(bench.order(tmp_path / 'vendor'))
    report = closeness(bench.weights(tmp_path / 'vendor' / 'weights_final'), history[-1], bench.start)
    assert all(item['ratio'] <= TIERS['wide'] for item in report.values()), report

    times = {
        'network': network,
        'io_type': io_type,
        'files_compared': compared,
        'tensors_vs_keras': len(report),
        'max_ratio_vs_keras': max(item['ratio'] for item in report.values()),
        'host_build_s': round(host_build, 2),
        'host_run_s': round(host_run, 3),
        'vendor_total_s': round(vendor['seconds'], 2),
        'vendor_csim_s': vendor['csim_seconds'],
        'vendor_compiler': vendor['compiler'],
    }
    (tmp_path / 'times.json').write_text(json.dumps(times, indent=1))
    shutil.copy(tmp_path / 'times.json', bench.project / 'vendor_csim_times.json')
    print('VENDOR-CSIM', json.dumps(times))
