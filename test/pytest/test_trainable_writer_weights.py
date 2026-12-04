"""INF-WRITER-WEIGHTS: firmware/training/trainable_weights.h loads the converted weights into the firmware's arrays."""

import keras
import numpy as np
import pytest
from trainable_utils import compiler, convert, fake_dense_kind, run_cpp  # noqa: F401

from hls4ml.trainable import config as tcfg

pytestmark = pytest.mark.usefixtures('fake_dense_kind')


def _build():
    inp = keras.Input((4,), name='x')
    hidden = keras.layers.Dense(3, activation='relu', name='hid')(inp)
    return keras.Model(inp, keras.layers.Dense(2, name='out')(hidden))


def _convert(tmp_path, edit=None):
    model = _build()
    config = tcfg.config_from_keras_model(model, optimizer='SGD', loss='mse', batch_size=2)
    if edit:
        edit(config)
    return model, convert(model, config, tmp_path / 'prj')


def _loaded_weights(tmp_path, hls_model):
    """Run load_initial_weights() and read back every weight array of the firmware, in hls4ml's variable order."""
    variables = list(hls_model.get_weight_variables())
    dump = ''.join(
        f'for (int i = 0; i < {v.data_length}; i++) printf("{v.name} %.10f\\n", (double){v.name}[i]);\n' for v in variables
    )
    src = (
        '#include <cstdio>\n#include "training/trainable_weights.h"\nint main() {\nload_initial_weights();\n' + dump + '}\n'
    )
    firmware = tmp_path / 'prj' / 'firmware'
    flags = ['-I', str(firmware), f'-DWEIGHTS_DIR="{firmware / "weights"}"']
    values = {}
    for line in run_cpp(tmp_path, src, flags=flags).splitlines():
        name, value = line.split()
        values.setdefault(name, []).append(float(value))
    return {name: np.array(array) for name, array in values.items()}


def test_the_initial_weights_are_the_keras_weights(tmp_path):
    model, hls_model = _convert(tmp_path)
    hls_model.write()
    loaded = _loaded_weights(tmp_path, hls_model)
    expected = {}
    for layer in ('hid', 'out'):
        kernel, bias = model.get_layer(layer).get_weights()
        index = [item.index for item in hls_model.get_layers() if item.name == layer][0]
        expected[f'w{index}'] = kernel.flatten()  # Latency strategy: Keras order
        expected[f'b{index}'] = bias
    assert set(loaded) == set(expected)
    for name, array in expected.items():
        np.testing.assert_allclose(loaded[name], array, atol=1e-8, err_msg=name)


def test_narrow_weight_types_quantize_the_keras_weights(tmp_path):
    def narrow(config):
        config['LayerName']['out']['Precision'] = {'weight': 'fixed<10,2>'}

    model, hls_model = _convert(tmp_path, edit=narrow)
    hls_model.write()
    loaded = _loaded_weights(tmp_path, hls_model)
    out = next(layer for layer in hls_model.get_layers() if layer.name == 'out')
    weights = loaded[out.get_weights('weight').name]
    kernel = model.get_layer('out').get_weights()[0].flatten()
    # the firmware holds the weight in its type: on the grid of the 8 fractional bits, one step from the Keras value at most
    np.testing.assert_allclose(weights * 256, np.round(weights * 256), atol=1e-6)
    error = np.abs(weights - kernel)
    assert 0 < error.max() < 2**-8


def test_weights_the_firmware_cannot_update_in_place_are_refused_before_writing(tmp_path):
    _, hls_model = _convert(tmp_path)
    hid = next(layer for layer in hls_model.get_layers() if layer.name == 'hid')
    hid.get_weights('weight').storage = 'bram'
    with pytest.raises(NotImplementedError, match='BRAM'):
        hls_model.write()
    assert not (tmp_path / 'prj' / 'firmware').exists()
