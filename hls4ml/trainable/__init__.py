"""On-device training for the Vivado and Vitis backends.

hls4ml loads this package as a backend plugin (entry point group ``hls4ml.backends``, see ``backends/plugin_loader.py``).
Registering it adds training firmware to the projects of models whose configuration sets ``Model.Trainable``; any other
model is written exactly as by upstream. The plugin only adds files: no upstream source is edited except
``pyproject.toml`` (the entry point), see ``docs/trainable/UPSTREAM_FILES.md``.
"""

REGISTERED = False


def register(register_backend=None, register_writer=None):
    """Entry point called by ``hls4ml.backends.plugin_loader``; the arguments are not used."""
    global REGISTERED
    from hls4ml.backends import get_backend
    from hls4ml.trainable import build, emit, hgq2, layers, scaled, steps, testbench, top  # noqa: F401  (these register the training steps)
    from hls4ml.trainable.attention import register_layers as register_attention_layers
    from hls4ml.trainable.passes import (
        SetTrainableAttributes,
        TrainableActivationFunctionTemplate,
        TrainableEinsumDenseFunctionTemplate,
        TrainableMergeFunctionTemplate,
        add_conversion_passes,
        replace_upstream_passes,
    )
    from hls4ml.trainable.templates import (
        MultiHeadAttentionConfigTemplate,
        MultiHeadAttentionFunctionTemplate,
        TrainableConv2DFunctionTemplate,
        TrainableDenseConfigTemplate,
        TrainableDenseFunctionTemplate,
        TrainableLayerNormalizationConfigTemplate,
        TrainableLayerNormalizationFunctionTemplate,
        TrainableSoftmaxConfigTemplate,
    )
    from hls4ml.trainable.writer import TrainableVitisWriter, TrainableVivadoWriter

    backend = get_backend('Vivado')
    backend.writer = TrainableVivadoWriter()
    get_backend('Vitis').writer = TrainableVitisWriter()  # the Vitis flows include vivado:optimize, where the pass is
    backend.register_pass('set_trainable_attributes', SetTrainableAttributes, flow='vivado:optimize')
    backend.register_pass('trainable_activation_function_template', TrainableActivationFunctionTemplate)
    backend.register_pass('trainable_merge_function_template', TrainableMergeFunctionTemplate)
    backend.register_pass('trainable_einsum_dense_function_template', TrainableEinsumDenseFunctionTemplate)
    register_attention_layers()
    backend.register_pass('multiheadattention_config_template', MultiHeadAttentionConfigTemplate)
    backend.register_pass('multiheadattention_function_template', MultiHeadAttentionFunctionTemplate)
    backend.register_pass('trainable_conv2d_function_template', TrainableConv2DFunctionTemplate)
    backend.register_pass('trainable_dense_config_template', TrainableDenseConfigTemplate)
    backend.register_pass('trainable_dense_function_template', TrainableDenseFunctionTemplate)
    backend.register_pass('trainable_softmax_config_template', TrainableSoftmaxConfigTemplate)
    backend.register_pass('trainable_layernormalization_config_template', TrainableLayerNormalizationConfigTemplate)
    backend.register_pass('trainable_layernormalization_function_template', TrainableLayerNormalizationFunctionTemplate)
    replace_upstream_passes()
    add_conversion_passes()
    hgq2.install()
    scaled.install()
    layers.load_all()
    REGISTERED = True
