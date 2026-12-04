"""Harness of the tests that run the generated training test bench: write a project, build it, run it, read the dumps.

``Bench`` is the unit: a Keras model with its training configuration, a data set, the written and built project, and ``run``,
which executes the bench in a directory of its own. ``read_weights`` reads a dump into the oracle's format
(``trainable_oracle.weights_of``).
"""

import itertools
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import keras
import numpy as np
from trainable_oracle import (
    MHA_TENSORS,
    RECURRENT_LAYERS,
    TIERS,
    closeness,
    layer_weights,
    loss_function,
    train_epochs,
    weights_of,
)
from trainable_utils import convert

from hls4ml.trainable import build
from hls4ml.trainable import config as tcfg


def save_rows(path, array):
    path.write_text('\n'.join(' '.join(repr(float(v)) for v in row) for row in array) + '\n')


NICE = 10


def niced(command):
    """The command run at a lower priority: the runs share the machine with other people's work."""
    return ['nice', '-n', str(NICE), *command]


# the losses of a classifier: the bench reports an accuracy for them
CLASSIFICATION_LOSSES = ('categorical_crossentropy', 'sparse_categorical_crossentropy', 'categorical_focal_crossentropy')


class Bench:
    """A written and built project with a data set; ``run`` executes it in its own output directory."""

    def __init__(
        self,
        root,
        model,
        x,
        y,
        optimizer,
        loss='mse',
        batch_size=4,
        epochs=3,
        seed=5,
        edit=None,
        heldout=None,
        io_type='io_parallel',
        reference=None,
        backend='Vivado',
    ):
        self.root = Path(root)
        # the oracle: Keras trains this model (a reference model where the firmware's layers differ from Keras')
        self.model = model if reference is None else reference
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.loss = loss
        self.config = tcfg.config_from_keras_model(
            model, optimizer=optimizer, loss=loss, batch_size=batch_size, epochs=epochs, seed=seed
        )
        if edit:
            edit(self.config)
        self.hls_model = convert(model, self.config, self.root / 'prj', io_type=io_type, backend=backend)
        self.hls_model.write()
        self.project = self.root / 'prj'
        self.x, self.y = x, y
        self.heldout = heldout
        save_rows(self.project / 'tb_data' / 'train_x.dat', self.x)
        save_rows(self.project / 'tb_data' / 'train_y.dat', self.y)
        if heldout is not None:
            save_rows(self.project / 'tb_data' / 'heldout_x.dat', heldout[0])
            save_rows(self.project / 'tb_data' / 'heldout_y.dat', heldout[1])
        self.exe = build.build(self.project)
        self.start = weights_of(self.model)
        self.log = self.root / 'runs.jsonl'

    def _execute(self, name, args):
        """Run the bench as a process of its own in the output directory ``name``; return its record and the directory."""
        out = self.root / name
        command = niced([str(self.exe), f'out={out}', *[f'{key}={value}' for key, value in args.items()]])
        started = time.time()
        result = subprocess.run(command, capture_output=True, text=True, cwd=self.project)
        losses = [float(line.split()[3]) for line in result.stdout.splitlines() if line.startswith('epoch')]
        record = {
            'name': name,
            'args': {
                key: value if isinstance(value, (bool, int, float, str, type(None))) else str(value)
                for key, value in args.items()
            },
            'epochs': args.get('epochs'),
            'seed': args.get('seed'),
            'returncode': result.returncode,
            'seconds': round(time.time() - started, 3),
            'final_loss': losses[-1] if losses else None,
            'out': str(out),
        }
        return record, out, result

    def _log(self, record):
        with open(self.log, 'a') as file:
            file.write(json.dumps(record) + '\n')

    def run(self, name, **args):
        """Run once, log one JSON line, return (stdout, output directory); a failing run raises."""
        record, out, result = self._execute(name, args)
        self._log(record)
        self.last = result  # the stderr of the latest run carries the progress table
        assert result.returncode == 0, result.stderr[-2000:]
        return result.stdout, out

    def run_all(self, runs, workers=4):
        """Run several (name, args) at once, each a process in its own directory; return [(stdout, directory)]."""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            done = list(pool.map(lambda run: self._execute(*run), runs))
        for record, _, result in done:
            self._log(record)
            assert result.returncode == 0, result.stderr[-2000:]
        return [(result.stdout, out) for _, out, result in done]

    def check(self, name, tier='wide', oracle=None, **args):
        """Run, compare the final weights with Keras trained on the order the bench wrote, log the verdict, return it.

        ``oracle`` overrides optimizer settings of the Keras side (to see a comparison fail on purpose).
        """
        record, out, result = self._execute(name, args)
        assert result.returncode == 0, result.stderr[-2000:]
        history = self.oracle(self.order(out), **(oracle or {}))
        report = closeness(self.weights(out / 'weights_final'), history[-1], self.start)
        record.update(
            tier=tier,
            max_ratio=max(item['ratio'] for item in report.values()),
            passed=all(item['ratio'] <= TIERS[tier] for item in report.values()),
            tensors=report,
        )
        self._log(record)
        return record

    def evaluate(self, directory, x=None, y=None):
        """Route (a') of the held-out check: Keras evaluates the held-out set (or ``x``, ``y``) with the weights of a dump.

        Returns the mean loss (as the firmware defines it) and the accuracy (None for a regression)."""
        x, y = self.heldout if x is None else (x, y)
        clone = keras.models.clone_model(self.model)
        for layer in clone.layers:
            if layer.get_weights():
                dumped = self.weights(directory)[layer.name]
                layer.set_weights(layer_weights(layer, dumped))
        predicted = clone.predict(np.asarray(x).reshape((-1, *clone.input_shape[1:])), verbose=0)
        sparse = self.loss == 'sparse_categorical_crossentropy'  # one label per sample: the index of the class
        y = np.asarray(y).reshape((-1, 1) if sparse else predicted.shape)
        loss = float(np.mean(np.asarray(loss_function(self.loss)(y, predicted))))
        labels = y[:, 0].astype(int) if sparse else y.argmax(axis=1)
        accuracy = float(np.mean(predicted.argmax(axis=1) == labels)) if self.loss in CLASSIFICATION_LOSSES else None
        return loss, accuracy

    def heldout_lines(self, out):
        """The bench's own held-out results: [(epoch, loss, accuracy)], accuracy -1 where it is not available."""
        return [
            (int(epoch), float(loss), float(accuracy))
            for epoch, loss, accuracy in (line.split() for line in (out / 'heldout.txt').read_text().splitlines())
        ]

    def weights(self, directory):
        """The dumped weights as the oracle's {layer: {'kernel', 'bias'}}."""
        return einsum_dense_weights(
            directory, self.hls_model, self.model, read_weights(directory, self.hls_model, self.model)
        )

    def order(self, out):
        return [[int(v) for v in line.split()] for line in (out / 'order.txt').read_text().splitlines()]

    def oracle(self, orders, **optimizer):
        """Keras trained on the orders the bench wrote (full batches only), with the weights after every epoch."""
        size, count = self.batch_size, len(self.x) // self.batch_size
        batches = [[order[b * size : (b + 1) * size] for b in range(count)] for order in orders]
        return train_epochs(self.model, self.x, self.y, batches, size, {**self.optimizer, **optimizer}, self.loss)


def einsum_dense_weights(directory, hls_model, model, result):
    """The EinsumDense layers of a dump in Keras' form: the kernel from hls4ml's layout (I, C, L1) back to the Keras
    kernel, and the bias, which hls4ml keeps as one value for every element of the output, reduced to the parameters of the
    Keras bias."""
    from hls4ml.trainable.layers.einsum import EinsumDenseKind

    read = lambda file: np.array([float(v) for v in Path(file).read_text().split(',')])  # noqa: E731
    layers = {layer.name: layer for layer in hls_model.get_layers()}
    for layer in model.layers:
        hls = layers.get(layer.name)
        if hls is None or hls.class_name != 'EinsumDense':
            continue
        shape = (hls.get_attr('n_inplace'), hls.get_attr('n_contract'), hls.get_attr('n_free_kernel'))
        kernel = read(Path(directory) / f'{hls.get_weights("weight").name}.txt').reshape(shape)
        result[layer.name]['kernel'] = hls.get_attr('to_original_kernel')(kernel)
        if len(layer.get_weights()) > 1:
            full = read(Path(directory) / f'{hls.get_weights("bias").name}.txt')
            groups = EinsumDenseKind.bias_groups(hls)
            parameters = np.zeros(int(groups.max()) + 1)
            parameters[groups] = full
            result[layer.name]['bias'] = parameters.reshape(layer.get_weights()[1].shape)
    return result


def read_weights(directory, hls_model, model):
    """A dump (the firmware's text format: one file per weight array, values separated by commas) as the oracle's format.

    The files are named by the weight variables of the layers (hls4ml names them by the index a layer had when it was
    created, which is not its index in the final graph when a pass replaced the layer, as for a pointwise convolution).
    A normalization layer's weights are 'scale' and 'bias': they are the oracle's 'kernel' and 'bias'; the slopes of a PReLU
    layer are its 'kernel'."""
    layers = {layer.name: layer for layer in hls_model.get_layers()}
    read = lambda file: np.array([float(v) for v in Path(file).read_text().split(',')])  # noqa: E731
    result = {}
    for layer in model.layers:
        if not layer.get_weights():
            continue
        weights = layers[layer.name].weights
        if 'embeddings' in weights:  # an Embedding layer: the table, (vocabulary, features) in both
            table = read(Path(directory) / f'{weights["embeddings"].name}.txt')
            result[layer.name] = {'kernel': table.reshape(layer.get_weights()[0].shape)}
            continue
        if type(layer).__name__ == 'MultiHeadAttention':  # four matrices and four biases, flat in Keras' memory order
            result[layer.name] = {}
            for name, value, tensor in zip(
                MHA_TENSORS, layer.get_weights(), ('query', 'query', 'key', 'key', 'value', 'value', 'output', 'output')
            ):
                part = name.split('_')[1]
                weight = weights[f'{tensor}_{"weight" if part == "kernel" else "bias"}']
                result[layer.name][name] = read(Path(directory) / f'{weight.name}.txt').reshape(value.shape)
            continue
        if (
            type(layer).__name__ == 'Bidirectional'
        ):  # the two cells, each as a recurrent layer: kernel, recurrent kernel, biases
            result[layer.name] = {}
            values = layer.get_weights()
            for direction, cell in (('forward', values[: len(values) // 2]), ('backward', values[len(values) // 2 :])):
                kernel, recurrent, bias = cell
                biases = [weights[f'{direction}_bias'], weights[f'{direction}_recurrent_bias']][: 1 if bias.ndim == 1 else 2]
                result[layer.name] |= {
                    f'{direction}_kernel': read(Path(directory) / f'{weights[f"{direction}_weight"].name}.txt').reshape(
                        kernel.shape
                    ),
                    f'{direction}_recurrent_kernel': read(
                        Path(directory) / f'{weights[f"{direction}_recurrent_weight"].name}.txt'
                    ).reshape(recurrent.shape),
                    f'{direction}_bias': np.stack([read(Path(directory) / f'{file.name}.txt') for file in biases]).reshape(
                        bias.shape
                    ),
                }
            continue
        if type(layer).__name__ in RECURRENT_LAYERS:  # kernel, recurrent kernel and the bias or the two biases, flat
            kernel, recurrent, bias = layer.get_weights()
            bias_files = [weights['bias'], weights['recurrent_bias']][: 1 if bias.ndim == 1 else 2]
            result[layer.name] = {
                'kernel': read(Path(directory) / f'{weights["weight"].name}.txt').reshape(kernel.shape),
                'recurrent_kernel': read(Path(directory) / f'{weights["recurrent_weight"].name}.txt').reshape(
                    recurrent.shape
                ),
                'bias': np.stack([read(Path(directory) / f'{file.name}.txt') for file in bias_files]).reshape(bias.shape),
            }
            continue
        kernel = next(weights[name] for name in ('scale', 'weight', 'param') if name in weights)  # param: PReLU's slopes
        data, shape = read(Path(directory) / f'{kernel.name}.txt'), layer.get_weights()[0].shape
        if layers[layer.name].get_attr('_weights_transposed', False) and len(shape) == 2:
            data = data.reshape(shape[::-1]).T
        elif layers[layer.name].get_attr('_weights_transposed', False) and len(shape) > 2:
            data = np.moveaxis(data.reshape(shape[-1], *shape[:-1]), 0, -1)  # a convolution: (n_filt, *window, n_chan)
        result[layer.name] = {'kernel': data.reshape(shape)}
        if len(layer.get_weights()) > 1:  # a layer without a bias has a zero one in the firmware that is not compared
            result[layer.name]['bias'] = read(Path(directory) / f'{weights["bias"].name}.txt')
    for name, item in result.items():  # a transposed convolution: hls4ml's weight matrix back into Keras' kernel
        if layers[name].class_name in ('Conv1DTranspose', 'Conv2DTranspose'):
            item['kernel'] = conv_transpose_kernel(layers[name], item['kernel'])
    return result


def conv_transpose_kernel(layer, flat):
    """Keras' kernel (kernel height, width, filters, channels) from the weight matrix that hls4ml's Vivado backend makes
    of it (``_split_conv_transpose_kernel``): a row for each channel of each kernel element, the elements ordered by their
    group in a block of output positions, a column for each filter."""
    axes = ['height', 'width'] if layer.class_name == 'Conv2DTranspose' else ['width']
    per_axis = []
    for axis in axes:
        stride, dilation = layer.get_attr(f'stride_{axis}'), layer.get_attr(f'dilation_{axis}')
        groups = [[] for _ in range(stride)]
        for tap in range(layer.get_attr(f'filt_{axis}')):
            groups[(tap * dilation) % stride].append(tap)
        per_axis.append(groups)
    elements = [
        taps
        for group_axes in itertools.product(*(range(len(groups)) for groups in per_axis))
        for taps in itertools.product(*(groups[g] for groups, g in zip(per_axis, group_axes)))
    ]
    n_chan, n_filt = layer.get_attr('n_chan'), layer.get_attr('n_filt')
    matrix = np.asarray(flat).reshape(len(elements) * n_chan, n_filt)
    kernel = np.zeros([layer.get_attr(f'filt_{axis}') for axis in axes] + [n_filt, n_chan])
    for slot, taps in enumerate(elements):
        kernel[taps] = matrix[slot * n_chan : (slot + 1) * n_chan].T
    return kernel
