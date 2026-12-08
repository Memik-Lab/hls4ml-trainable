<p align="center">
   <img src="docs/img/hls4ml_trainable_logo.png" alt="hls4ml trainable" width="480"/>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.08425"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.08425-b31b1b.svg"></a>
  <a href="https://doi.org/10.5281/zenodo.24985932"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24985932.svg"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-red.svg"></a>
  <a href="https://github.com/fastmachinelearning/hls4ml"><img alt="built on hls4ml" src="https://img.shields.io/badge/built%20on-hls4ml-blue.svg"></a>
</p>

# hls4ml-trainable: on-chip training hardware from Keras models

[hls4ml](https://github.com/fastmachinelearning/hls4ml) turns a trained neural network into C++ ready for high-level
synthesis (HLS), but the hardware it produces can only run inference. **hls4ml-trainable** is a plugin for hls4ml that,
from the same Keras model and configuration, also generates the backward pass, the loss gradient and the optimizer update,
so that the generated design **trains on the chip, in the fixed-point arithmetic of the hardware**.

* **Additive.** The plugin adds new files and changes four of hls4ml's own
  ([docs/trainable/UPSTREAM_FILES.md](docs/trainable/UPSTREAM_FILES.md)). A project written with training disabled is
  file-for-file identical to stock hls4ml, and a test checks it.
* **Broad.** Dense, convolutional (also transposed), depthwise and separable layers, pooling, normalization, merges,
  attention, embedding and recurrent layers; sixteen activations, eleven losses and six optimizers; both of hls4ml's I/O
  modes (`io_parallel` and `io_stream`). Quantized layers from QKeras and HGQ2 train as their libraries train them.
* **Verified.** Every kernel, and whole networks in seven integration groups, are checked by training the generated C++ in
  C simulation and comparing the resulting weights with Keras trained on the same samples; 1,946 automated tests pass.

The method and the measurements are in the paper: [arXiv:2612.08425](https://arxiv.org/abs/2612.08425).

## Install

This repository is hls4ml (forked at upstream commit `e665fdcb5`) with the plugin added; it installs as the `hls4ml` package,
in place of the stock one:

```bash
pip install "git+https://github.com/Memik-Lab/hls4ml-trainable.git"
```

It needs Keras 3, and a C++ compiler named by `CXX` to build and run the training test bench. Synthesis uses the Vitis or
Vivado HLS tools, as in hls4ml.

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

A model whose configuration sets `Model.Trainable` gets, next to the inference firmware, one training step in C++ (forward
pass, loss, backward pass, weight update), a test bench that trains on data files and a build script. Any other model is
converted exactly as stock hls4ml converts it.

## Documentation

| Document | What it covers |
|---|---|
| [docs/trainable/README.md](docs/trainable/README.md) | the plugin in detail: configuration, coverage, tests |
| [docs/trainable/LAYERS.md](docs/trainable/LAYERS.md) | what each layer group does in training, and what is refused |
| [docs/trainable/NUMERICS.md](docs/trainable/NUMERICS.md) | where a trainable project's arithmetic differs from stock hls4ml, and why |
| [docs/trainable/QUANTIZED-TRAINING.md](docs/trainable/QUANTIZED-TRAINING.md) | training QKeras and HGQ2 layers |
| [docs/trainable/synthesis/](docs/trainable/synthesis/README.md) | C-synthesis records of the training step (Vitis HLS 2024.1) |
| [docs/trainable/UPSTREAM_FILES.md](docs/trainable/UPSTREAM_FILES.md) | every hls4ml file the plugin changes, with the reason |
| [docs/trainable/EXTENSION-POINTS.md](docs/trainable/EXTENSION-POINTS.md) | where the plugin relies on hls4ml's internals |

For hls4ml itself (inference, backends, configuration), see the
[hls4ml documentation](https://fastmachinelearning.org/hls4ml).

## Relation to hls4ml

hls4ml-trainable is built on hls4ml and is offered to its maintainers; the form of the contribution (an external plugin on
an extended extension interface) is being discussed in
[fastmachinelearning/hls4ml#1636](https://github.com/fastmachinelearning/hls4ml/discussions/1636). All of hls4ml's code and
history are kept here under its license; questions about hls4ml itself belong upstream.

## Citation

If you use hls4ml-trainable, please cite the paper (also in [CITATION.cff](CITATION.cff)); the software itself is archived on
Zenodo, [doi:10.5281/zenodo.24985932](https://doi.org/10.5281/zenodo.24985932) (all versions):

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

and hls4ml itself, as its [README](https://github.com/fastmachinelearning/hls4ml#citation) asks; its papers are also listed
under `references` in [CITATION.cff](CITATION.cff).

## License

Apache License 2.0, the license of hls4ml ([LICENSE](LICENSE)).
