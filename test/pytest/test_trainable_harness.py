"""HAR-HARNESS: the host csim harness: a run is a process in a directory of its own, compared with Keras, one JSON line."""

import json
import subprocess

import keras
import numpy as np
import pytest
from trainable_harness import Bench, niced
from trainable_oracle import closeness
from trainable_utils import compiler

LR = 0.0625


def _model():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    compiler()
    keras.utils.set_random_seed(0)  # the initial weights are part of the experiment
    rng = np.random.default_rng(2)
    x = np.round(rng.uniform(-1, 1, (8, 4)) * 256) / 256
    y = np.tanh(x @ rng.uniform(-1, 1, (4, 2)))
    return Bench(tmp_path_factory.mktemp('harness'), _model(), x, y, {'name': 'SGD', 'learning_rate': LR}, batch_size=4)


def _lines(bench):
    return [json.loads(line) for line in bench.log.read_text().splitlines()] if bench.log.exists() else []


def test_every_run_adds_one_json_line(bench):
    before = len(_lines(bench))
    bench.run('json', epochs=2, seed=7)
    lines = _lines(bench)
    assert len(lines) == before + 1
    line = lines[-1]
    assert (line['name'], line['returncode'], line['seed'], line['epochs']) == ('json', 0, 7, 2)
    assert line['args'] == {'epochs': 2, 'seed': 7}
    assert line['seconds'] >= 0 and line['out'].endswith('json')
    assert line['final_loss'] == pytest.approx(
        float(bench.run('json_again', epochs=2, seed=7)[0].splitlines()[-1].split()[3])
    )


def test_a_check_compares_with_keras_and_logs_the_result(bench):
    result = bench.check('check', tier='wide', epochs=3, seed=1)
    assert result['passed'] and result['max_ratio'] < 1e-4
    line = _lines(bench)[-1]
    assert (line['name'], line['tier'], line['passed']) == ('check', 'wide', True)
    assert line['max_ratio'] == pytest.approx(result['max_ratio'])


def test_a_check_against_the_wrong_oracle_fails_and_says_so(bench):
    result = bench.check('wrong', tier='wide', epochs=3, seed=1, oracle={'learning_rate': 4 * LR})
    assert not result['passed'] and result['max_ratio'] > 1e-4
    assert _lines(bench)[-1]['passed'] is False


def test_runs_in_parallel_equal_runs_one_by_one(bench):
    runs = [(f'parallel_{seed}', {'epochs': 2, 'seed': seed}) for seed in (1, 2, 3)]
    before = len(_lines(bench))
    parallel = bench.run_all(runs)
    assert len({out for _, out in parallel}) == 3  # one directory each
    assert len(_lines(bench)) == before + 3
    for (_, args), (_, out) in zip(runs, parallel):
        _, alone = bench.run(f'alone_{args["seed"]}', **args)
        assert (out / 'weights_final' / 'w2.txt').read_bytes() == (alone / 'weights_final' / 'w2.txt').read_bytes()


def test_runs_are_niced():
    result = subprocess.run(niced(['nice']), capture_output=True, text=True)
    assert result.stdout.strip() == '10'


def test_closeness_is_the_error_relative_to_the_update():
    start = {'a': {'kernel': np.zeros(2), 'bias': np.zeros(1)}}
    want = {'a': {'kernel': np.array([1.0, -2.0]), 'bias': np.array([0.0])}}
    got = {'a': {'kernel': np.array([1.1, -2.0]), 'bias': np.array([0.5])}}
    report = closeness(got, want, start)
    assert report['a/kernel']['ratio'] == pytest.approx(0.05)
    assert report['a/bias']['ratio'] == pytest.approx(0.5)  # no update: the error is taken as it is
