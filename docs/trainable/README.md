# hls4ml trainable: on-device training for hls4ml

An hls4ml plugin that adds training firmware to the Vivado and Vitis backends. A model whose configuration sets
`Model.Trainable` gets, next to the inference firmware that hls4ml writes, a training step in C++ (forward pass, backward
pass, loss, optimizer update, in fixed point), a test bench and a build script. Any other model is converted exactly as
before. The plugin is a separate package loaded through the `hls4ml.backends` entry point; the only upstream files it
changes are listed in [UPSTREAM_FILES.md](UPSTREAM_FILES.md), and where it touches hls4ml's internals in
[EXTENSION-POINTS.md](EXTENSION-POINTS.md).

## Use

```python
import hls4ml
from hls4ml.trainable.config import config_from_keras_model

config = config_from_keras_model(
    model, optimizer={'name': 'SGD', 'learning_rate': 0.1}, loss='categorical_crossentropy', batch_size=4
)
hls_model = hls4ml.converters.convert_from_keras_model(
    model, hls_config=config, backend='Vitis', io_type='io_parallel', output_dir='prj', part='xcvu9p-flga2577-2-e'
)
hls_model.write()  # firmware/training/*, <project>_train.cpp and build_train.sh next to the usual files
```

`build_train.sh` (or `hls4ml.trainable.build`) compiles the test bench with the C++ compiler named by `CXX`. The keys of the
`Model` and `LayerName` sections that the plugin reads are listed at the top of `hls4ml/trainable/config.py`; a misspelled key,
an unknown optimizer option or a rule the firmware does not implement is an error.

## What is covered

* Layers: Dense, Conv1D and Conv2D (also depthwise, separable and transposed), ReLU and the other activations (ELU, PReLU,
  ThresholdedReLU, softplus, softsign, hard sigmoid and tanh, GELU, swish), Softmax, BatchNormalization, LayerNormalization,
  MultiHeadAttention (self-attention), EinsumDense, Embedding, SimpleRNN, GRU, LSTM and Bidirectional, pooling (1D and 2D,
  also global), padding, cropping, up-sampling, Permute, the merges (Add, Subtract, Multiply, Average, Maximum, Minimum, Dot,
  Concatenate) and reshaping. What each of the later groups does and what is refused: [LAYERS.md](LAYERS.md).
* Optimizers: SGD (with momentum and Nesterov), Adam, Adagrad, Adadelta, RMSprop. Losses: mean squared, absolute and
  logarithmic error, mean absolute percentage error, categorical (also sparse) and binary cross-entropy, KL divergence,
  cosine similarity.
* Quantized layers of QKeras and HGQ2 train through a hidden full-precision copy of their weights
  ([QUANTIZED-TRAINING.md](QUANTIZED-TRAINING.md)).
* io_parallel and io_stream. The Latency strategy for the training kernels, and the Resource strategy for Dense and Conv2D
  layers, whose weights then sit in a RAM that the update can write ([NUMERICS.md](NUMERICS.md)).
* [NUMERICS.md](NUMERICS.md) says where a trainable project differs from stock hls4ml and why.
* [synthesis/](synthesis/README.md) has the C synthesis records of the training step (Vitis HLS 2024.1) and the scripts that
  make them.

## Tests

`test/pytest/test_trainable_*.py` (the helpers are `trainable_*.py`). Every kernel is compared bit for bit with a model of
the same arithmetic and with Keras as the oracle where one exists; tests that build C++ need `CXX` set and are skipped
without it. `test_trainable_additive.py` and `test_trainable_stock_equivalence.py` check that the plugin changes nothing for
a model that is not trainable; both compare with a pinned upstream commit, which they read from the git tag named in the
test (`git tag trainable-base-e665fdcb5 e665fdcb5`); they are skipped when the tag is missing.

## Paper

M. Blanco Valentin, R. Forelli, H. Guo, E. Gindlesperger and S. Ogrenci, "hls4ml-trainable: generating on-chip training
hardware from Keras models with hls4ml", [arXiv:2612.08425](https://arxiv.org/abs/2612.08425) (2026). If you use the plugin,
please cite it (also in [CITATION.cff](../../CITATION.cff)), together with hls4ml itself:

```bibtex
@misc{BlancoValentin:2026hls4mltrainable,
    author        = "Blanco Valentin, Manuel and Forelli, Ryan and Guo, Houxuan and Gindlesperger, Ethan and Ogrenci, Seda",
    title         = "{hls4ml-trainable: generating on-chip training hardware from Keras models with hls4ml}",
    eprint        = "2612.08425",
    archivePrefix = "arXiv",
    primaryClass  = "cs.AR",
    year          = "2026"
}
```
