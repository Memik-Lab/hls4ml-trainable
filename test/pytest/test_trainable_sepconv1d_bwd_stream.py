"""SEPCONV1D-BWD-S: SeparableConv1D trains as the pair of layers hls4ml turns it into, in io_stream.

The same as test_trainable_sepconv1d_bwd.py: the network trains in io_stream bit for bit like io_parallel and like the Keras
model of the two layers; a same-padded one has the ZeroPadding1D node of io_stream on its gradient path."""

import filecmp

import keras
import pytest
from test_trainable_sepconv1d_bwd import _data, _pair
from trainable_harness import Bench
from trainable_utils import compiler


@pytest.mark.parametrize('name,kwargs', [('same', dict()), ('strided', dict(strides=2))])
def test_a_network_with_a_separable_convolution_trains_in_io_stream(tmp_path, name, kwargs):
    compiler()
    keras.utils.set_random_seed(4)
    model, reference = _pair(**kwargs)
    x, y = _data()
    benches = {
        io_type: Bench(
            tmp_path / io_type,
            model,
            x,
            y,
            {'name': 'SGD', 'learning_rate': 2**-5},
            batch_size=4,
            io_type=io_type,
            reference=reference,
        )
        for io_type in ('io_parallel', 'io_stream')
    }
    result = benches['io_stream'].check(name, tier='wide', epochs=4, seed=1)
    assert result['passed'], result['tensors']
    out = {io_type: bench.run('equal', epochs=4, seed=1)[1] for io_type, bench in benches.items()}
    for path in sorted((out['io_parallel'] / 'weights_final').iterdir()):
        assert filecmp.cmp(path, out['io_stream'] / 'weights_final' / path.name, shallow=False), path.name
    top = (benches['io_stream'].project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    assert 'depthwise_conv1d_backpass_stream' in top and 'conv1d_backpass_stream' in top
