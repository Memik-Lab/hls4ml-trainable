# Where the trainable plugin touches hls4ml

The plugin adds on-device training firmware to the Vivado and Vitis backends. It is a separate package (`hls4ml/trainable/`,
C++ in `hls4ml/templates/trainable/`) loaded through the `hls4ml.backends` entry point. A model whose configuration does not
set `Model.Trainable` is converted and written as upstream does; `test/pytest/test_trainable_additive.py` checks that no
upstream file changes except the four below.

For each place: what the plugin does, what hls4ml offers today, and what a wider extension API would have to give.

| # | Place | What the plugin does | hls4ml today | What an extended API would need |
|---|---|---|---|---|
| 1 | **Entry point** (`pyproject.toml`) | `hls4ml.backends` entry `trainable = hls4ml.trainable:register`. `register()` ignores the two functions it is given and changes the existing Vivado and Vitis backends. | `backends/plugin_loader.py` calls `register(register_backend, register_writer)`: made for adding a new backend. | A way to say "extend backend X" (and a load order between plugins); a documented context object instead of module globals. |
| 2 | **Writers** (`trainable/writer.py`) | Subclasses of `VivadoWriter` and `VitisWriter` replace `backend.writer`. `write_hls` first checks the configuration, calls the stock one, runs the registered training steps (they add files), then calls `write_tar` again. | One writer per backend, set by assignment; `write_hls` is one long method; the archive is made before a plugin could add files. | Hooks before and after the stock write; a list of extra files the writer includes in the archive; writers that stack instead of replacing each other. |
| 3 | **Optimizer passes** (`trainable/passes.py`) | `backend.register_pass(..., flow='vivado:optimize')` for the pass that marks layers (`SetTrainableAttributes`). Four more passes are inserted first in the `convert` flow with `flow_map['convert'].optimizers.insert(0, ...)`. Five upstream passes (`fuse_batch_normalization`, `remove_nop_batch_normalization`, `qkeras_factorize_alpha` and the config templates of EinsumDense of the two backends) are swapped by name inside every flow's `optimizers` list for subclasses that step aside in a trainable model or change what they write. | `register_pass` with a flow appends; flows are plain mutable lists; no way to order a pass or turn an upstream pass off for one model. | Insert before or after a named pass; a supported "skip this pass when ..." switch; a per-model flag that passes can read. |
| 4 | **Layer templates** (`trainable/templates.py`) | Subclasses of upstream's config and call templates (Dense, Conv2D, Merge/Concatenate/Dot, EinsumDense, Softmax, LayerNormalization, Activation) registered with `backend.register_pass`. They run after upstream's, then edit its text: a regex on one `typedef` of the softmax config, a different call and include for layer normalization, an extra `include_header` for GELU, swish and the stream kernel of Dot, the name of the kernel of a trained Dense or Conv2D layer of the Resource strategy (`DenseResource_rf_` becomes `DenseResourceRam_rf_`, `conv_2d_cl` becomes `conv_2d_ram_cl`), and, for EinsumDense with io_stream, a config written as for io_parallel because upstream's template asserts the io type. | Templates are classes per layer type; the call is a format string; `_default_config_params` and `_default_function_params` are protected helpers the subclasses use. | A kernel choice per layer and strategy by name (header plus function), instead of text substitution; extra parameters and typedefs for the config struct. Text substitution is fragile: when upstream rewrote the softmax (#1542, after the commit this branch is based on) the typedef the regex looks for changed, and the plugin's softmax handling needs a port to run on current main. |
| 5 | **New layer type** (`trainable/attention.py`) | `MultiHeadAttention` as one layer: `register_layer`, a Keras 3 handler, config and call templates. Self-attention only. | `register_layer` is public; the Keras 3 handler registry (`converters/keras_v3/_base.registry`) is a module dictionary. | A decorator to register a Keras 3 handler; backends listed per layer (the layer works for training only). |
| 6 | **Converter handlers** (`trainable/hgq2.py`, `scaled.py`) | Wraps handlers in `converters/keras_v3/_base.registry` (`registry[path] = Wrapper(handler)`) for HGQ2 and for scaled quantizers: the full-precision weights and the widths of the quantizers are copied into the layer dictionary. | Handlers return the quantized weights only; the registry is mutable. | An "after handler" hook that may add data from the Keras layer to the node; or keep the latent weights of HGQ2 layers. |
| 7 | **Template directory** (`trainable/steps.py`) | `hls4ml/templates/trainable/{autograd,losses,bench,nnet_utils}` are copied verbatim into the project's `firmware/`. Every header name is new; no upstream header is replaced. | The writer copies the template directory of the backend. A plugin copies its own files in a step after the write. | A registered extra template directory per backend, copied and archived by the writer, with a place in the project for plugin files. |
| 8 | **Configuration** (`trainable/config.py`) | New keys in `HLSConfig`: `Model.Trainable, Optimizer, Losses, BatchSize, Epochs, Seed, StrictBackward, StaticStorage, ForwardStyle, SoftmaxTables, HiddenBits, HiddenIntegerBits, ScaleExponents` and per layer `Trainable, Backward, HiddenBits, HiddenIntegerBits`. Read raw from `model.config.config['HLSConfig']`; a misspelled key is an error, but only inside the plugin. `hls4ml.trainable.config.config_from_keras_model` wraps the stock helper and adds the optimizer and the loss. | Unknown keys pass through unchecked. `LayerName.<layer>.Trainable` is already a layer attribute. | A way for a plugin to declare a configuration section (keys, types, defaults, checks) that the stock validation and `config_from_keras_model` know about. |
| 9 | **Layer attributes** | The plugin sets `trainable` and `training_types` (the training precisions as `NamedType`) on every layer, and a few bookkeeping flags, with `set_attr`; it reads `model.config.get_precision` and `backend.convert_precision_string`. | `set_attr` accepts anything; the types of a layer are those its class declares. | Declare extra attributes and types on existing layer classes (backward types such as gradient and accumulator), listed and validated like the others. |
| 10 | **Project files** (`trainable/top.py`, `emit.py`, `testbench.py`, `build.py`) | New files only: `firmware/training/*.h`, `<project>_train.cpp`, `build_train.sh`, `firmware/weights/*_hidden.txt`. The training top reads the layer config structs that upstream wrote in `parameters.h`; it calls `writer._make_array_pragma` (private). | The stock project is written first and left as it is. | A public name for `_make_array_pragma`; a stable description of what `parameters.h` declares per layer (struct names). |

## Internal API in use (not documented or stable)

`writer._make_array_pragma`; `model.config.config['HLSConfig']` and `model.config.{model_precision, layer_name_precision,
layer_type_precision}`; `model.graph`; `Layer._expected_attributes` and `node.expected_attributes`; `flow_map` and the
`.optimizers` lists; `get_available_passes`; `converters.keras_v3._base.{registry, KerasV3LayerHandler}`; the upstream
classes the plugin subclasses (`VivadoWriter`, `VitisWriter`, `ActivationFunctionTemplate`, `DenseConfigTemplate`, `DenseFunctionTemplate`, `Conv2DFunctionTemplate`, `MergeFunctionTemplate`, `EinsumDenseConfigTemplate`, `EinsumDenseFunctionTemplate`, `SoftmaxConfigTemplate`, `LayerNormalizationConfigTemplate`, `FuseBatchNormalization`, `RemoveNopBatchNormalization`,
`QKerasFactorizeAlpha`); private attributes of Keras layers (`_query_dense` and its three siblings of
`MultiHeadAttention`). Anything that changes in these breaks the plugin without a warning.

## The four upstream edits

1. `pyproject.toml`: one line, the entry point of row 1. Without it the plugin is not found.
2. `README.md`: one line linking `docs/trainable/README.md`. Optional.
3. `hls4ml/converters/keras_v3/conv.py`: one line. A Keras 3 `SeparableConv2D` has `depthwise_kernel` and `pointwise_kernel`
   and no `kernel`, so the handler asked for a weight that does not exist and no separable convolution converted. It is a bug
   fix that stands on its own; it can be proposed as a separate pull request.
4. `CITATION.cff`: replaced by the citation file of this software (hls4ml's own, with its papers, is kept in `references`).
   Metadata only; a copy of upstream's file is not needed for anything the plugin does.

## Suggested order for the meeting

Rows 3 and 2 first (order of passes, hooks around the writer): without them the plugin has to rewrite flow lists and replace
the writer. Then 4 and 7 (kernel choice by name, template directory), which remove the text substitution and the file copy.
Rows 5, 6, 8 and 9 are smaller and can follow.
