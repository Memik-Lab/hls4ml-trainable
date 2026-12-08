# Upstream files this branch touches

This branch is upstream `main` at `e665fdcb5cff66a2376096458b67d69cdde7ed9e` (tag `trainable-base-e665fdcb5`) plus
our files. Everything else is added in new files and directories. Every change to a file that exists upstream is listed
here with its reason; `test/pytest/test_trainable_additive.py` fails when a modified upstream file is missing from this list.

| File | Reason |
|---|---|
| `README.md` | replaced by the README of hls4ml-trainable (what it is, install, use, citation); hls4ml's own README stays upstream and is linked from it |
| `pyproject.toml` | the `hls4ml.backends` entry point that loads the plugin |
| `CITATION.cff` | replaced by the citation file of this software; hls4ml's own, with its papers, is kept in its `references` (metadata only) |
| `hls4ml/converters/keras_v3/conv.py` | one line: a Keras 3 `SeparableConv2D` has `depthwise_kernel` and `pointwise_kernel`, no `kernel`, so the handler loaded a weight that does not exist and no separable convolution could be converted; it stands on its own and can be offered upstream (`test_trainable_sepconv2d_bwd.py`) |
