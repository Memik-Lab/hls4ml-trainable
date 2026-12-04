"""Optimizer passes of the trainable plugin (registered in the ``vivado:optimize`` flow)."""

from math import ceil, log2

from hls4ml.backends.template import FunctionCallTemplate
from hls4ml.backends.vivado.passes.core_templates import ActivationFunctionTemplate
from hls4ml.backends.vivado.passes.einsum_dense import EinsumDenseConfigTemplate, EinsumDenseFunctionTemplate
from hls4ml.backends.vivado.passes.merge_templates import MergeFunctionTemplate
from hls4ml.model.attributes import TypeAttribute
from hls4ml.model.layers import (
    Activation,
    BatchNormalization,
    Concatenate,
    Dot,
    EinsumDense,
    HardActivation,
    Input,
    Merge,
)
from hls4ml.model.optimizer import ModelOptimizerPass, OptimizerPass
from hls4ml.model.optimizer.passes.batchnorm_opt import RemoveNopBatchNormalization
from hls4ml.model.optimizer.passes.bn_fuse import FuseBatchNormalization
from hls4ml.model.types import FixedPrecisionType, NamedType, RoundingMode, SaturationMode, UnspecifiedPrecisionType
from hls4ml.trainable.config import (
    TRAINING_PRECISION_VARS,
    ConfigError,
    layer_softmax_tables,
    layer_trainable,
    parse_training_config,
)
from hls4ml.trainable.scaled import FactorizeAlphaForTraining


class SetTrainableAttributes(OptimizerPass):
    """Mark every layer of a trainable model with ``trainable`` and ``training_types`` (the training precisions)."""

    name = 'set_trainable_attributes'

    def match(self, node):
        # not on 'trainable': hls4ml copies LayerName.<layer>.Trainable into that attribute before the passes run
        if isinstance(node, Input) or node.get_attr('training_types') is not None:
            return False
        return parse_training_config(node.model.config.config['HLSConfig']).trainable

    def transform(self, model, node):
        hls_config = model.config.config['HLSConfig']
        node.set_attr('trainable', layer_trainable(hls_config, node.name, parse_training_config(hls_config)))
        types = {}
        for var in TRAINING_PRECISION_VARS:
            precision, _ = model.config.get_precision(node, var)
            if isinstance(precision, UnspecifiedPrecisionType):
                # 'auto' (the ApplyAlpha layer of a scaled quantizer has an inferred output type): the training types
                # are the model's
                fallback = model.config.model_precision.get(var) or model.config.model_precision.get('default')
                precision = model.config.backend.convert_precision_string(fallback)
            types[var] = NamedType(f'{node.name.lower()}_{var}_t', precision)
        node.set_attr('training_types', types)
        return False


SOFTMAX_TABLE_SIZE = 1024  # hls4ml's default table size
SOFTMAX_ADDRESS_CAP = 16  # address bits of the inverse table of the rule


class ApplySoftmaxTablePrecisions(OptimizerPass):
    """In a trainable model, set the types of the softmax tables.

    ``LayerName.<softmax>.Precision.exp_table``, ``inv_table`` and ``inv_inp`` (also ``LayerType.Softmax`` and the model's
    ``Precision``) are read by hls4ml for no layer: the types stay ``fixed<18,8,RND,SAT>`` and only ``accum`` applies. Here
    a value that is set applies.

    The type of the sum of the exponentials, ``inv_inp``, also addresses the inverse table, by its top bits. In
    ``fixed<18,8>`` half of the table is for negative values and the positive half spans 0 to 128, so over sums of 1 to 10
    its bins are 0.25 wide, read at the lower edge: the probabilities add up to 0.999 to 1.244. Unless a type is set or the
    layer has ``SoftmaxTables: 'stock'`` (the key of the model, or of the layer), a trainable model gets
    ``ufixed<N, I, RND_CONV, SAT>``, ``I = ceil(log2(classes + 1))`` the integer bits that hold the largest sum (the table
    spans 0 to 2^I) and ``N`` the address bits of the table: the sum is rounded to the nearest entry, ties to even, instead
    of being read at the lower edge of its bin. The mean of sum(p) - 1 over random logits of ten classes goes from +0.0044
    to -0.00006 at the default 1024 entries, the largest error of a probability from 0.0162 to 0.0097, and nothing is added
    to the tables or to the forward pass. A model that is not trained is converted as hls4ml does."""

    name = 'apply_softmax_table_precisions'
    keys = ('exp_table', 'inv_table', 'inv_inp')

    def match(self, node):
        return node.class_name == 'Softmax' and not node.get_attr('table_precisions_applied') and _trainable_model(node)

    @staticmethod
    def explicit(model, node, key):
        """The precision set for the layer, its type or the model; None where nothing is.

        A value equal to hls4ml's own default is not a setting: with the backend named, hls4ml's ``config_from_keras_model``
        lists the default of every type of every layer (``exp_table``, ``inv_table`` and ``inv_inp`` of a softmax among
        them, at granularity 'name'), and taking those for choices would keep hls4ml's tables in every such configuration.
        The stock tables are asked for with ``SoftmaxTables: 'stock'``."""
        config = model.config
        default = next(
            (str(a.default) for a in node.expected_attributes if isinstance(a, TypeAttribute) and a.name == f'{key}_t'), None
        )
        for precisions, name in (
            (config.layer_name_precision, f'{node.name.lower()}_{key}'),
            (config.layer_type_precision, f'{node.class_name.lower()}_{key}'),
            (config.model_precision, key),
        ):
            if precisions.get(name) is not None:
                precision = config.backend.convert_precision_string(precisions[name])
                return None if str(precision) == default else precision
        return None

    @staticmethod
    def inverse_table_size(model, node, classes):
        """The entries of the inverse table of a softmax in the unbiased mode (docs/trainable/NUMERICS.md).

        An explicit ``InvTableSize`` of the layer is the size; else an explicit ``TableSize`` (not hls4ml's 1024, which its
        configuration helper also writes for every softmax) sets both tables, as in hls4ml. Else the rule: the address has
        ``ceil(log2(classes + 1)) + F`` bits, F the smallest number of fraction bits of ``exp_table_t``, ``accum_t`` and
        ``inv_table_t`` (the grid the sums and the entries live on; a type that is not fixed yet counts as hls4ml's 10),
        at most ``SOFTMAX_ADDRESS_CAP``: the sum rounded to that address is exact, and the probabilities add up to 1 also for
        a model whose largest probability is close to 1. The exp table keeps its size."""
        explicit = model.config.get_layer_config_value(node, 'InvTableSize')
        if explicit is not None:
            return int(explicit)
        table = int(node.get_attr('table_size', SOFTMAX_TABLE_SIZE))
        if table != SOFTMAX_TABLE_SIZE:
            return table
        fractions = []
        for name in ('exp_table_t', 'accum_t', 'inv_table_t'):
            attribute = node.get_attr(name)
            precision = getattr(attribute, 'precision', None)
            fractions.append(precision.width - precision.integer if isinstance(precision, FixedPrecisionType) else 10)
        bits = min(SOFTMAX_ADDRESS_CAP, ceil(log2(classes + 1)) + max(0, min(fractions)))
        return 2**bits

    def transform(self, model, node):
        node.set_attr('table_precisions_applied', True)
        for key in self.keys:
            precision = self.explicit(model, node, key)
            if precision is not None:
                node.set_attr(f'{key}_t', NamedType(f'{node.name.lower()}_{key}_t', precision))
        hls_config = model.config.config['HLSConfig']
        tables = layer_softmax_tables(hls_config, node.name, parse_training_config(hls_config))
        if (
            tables == 'unbiased'
            and self.explicit(model, node, 'inv_inp') is None
            and node.get_attr('implementation') != 'argmax'
        ):
            classes = node.get_attr('n_in') // node.get_attr('n_inner', 1) // node.get_attr('n_outer', 1)
            # the inverse table has the entries the sums need (inverse_table_size) and the template reads them from the layer
            entries = self.inverse_table_size(model, node, classes)
            node.set_attr('exp_table_size', int(node.get_attr('table_size', SOFTMAX_TABLE_SIZE)))
            node.set_attr('inv_table_size', entries)
            # the sum is held in a type as wide as the address of the table: converting it rounds it to the nearest entry,
            # and the entry is that value; ties to even, because the sums are multiples of 2^-10 and the one half a bin
            # away would otherwise always read the entry above
            address_bits = max(1, ceil(log2(entries)))
            sum_range = FixedPrecisionType(
                address_bits,
                ceil(log2(classes + 1)),
                signed=False,
                rounding_mode=RoundingMode.RND_CONV,
                saturation_mode=SaturationMode.SAT,
            )
            node.set_attr('inv_inp_t', NamedType(f'{node.name.lower()}_inv_inp_t', sum_range))
        return False


class KeepDeclaredWidths(ModelOptimizerPass):
    """A trainable HGQ2 model keeps the widths its quantizers declare.

    hls4ml's bit-exact pass shrinks the types of the weights, the sums and the quantizer layers to what the values at
    conversion need; training changes the values. A trainable model with HGQ2 layers is converted with ``BitExact`` off (the
    types are those of the configuration, the quantizer layers apply their own widths), and asking for it is an error."""

    name = 'keep_declared_widths'

    def __init__(self):
        pass

    def transform(self, model):
        hls_config = model.config.config['HLSConfig']
        if not parse_training_config(hls_config).trainable:
            return False
        if not any(
            node.class_name == 'FixedPointQuantizer' or str(node.attributes.get('module', '')).startswith('hgq.')
            for node in model.graph.values()
        ):
            return False
        section = hls_config['Model']
        if section.get('BitExact'):
            raise ConfigError(
                'BitExact: True derives the widths of the weights and of the quantizers from the values they have at '
                'conversion, and training changes them: a trainable HGQ2 model keeps the declared widths (BitExact is off)'
            )
        section['BitExact'] = False
        return False


def _trainable_model(node):
    return parse_training_config(node.model.config.config['HLSConfig']).trainable


class FuseBatchNormalizationUnlessTrainable(FuseBatchNormalization):
    """Upstream's fusion of a BatchNormalization layer into the Dense or Conv layer before it, except in a trainable model.

    The fused layer would train the product of the scale and the weights, a different parameterization from the Keras
    model's, which trains the scale and the bias of the normalization layer: the layer stays a layer of its own. Any other
    model is converted as upstream does."""

    def match(self, node):
        return isinstance(node, BatchNormalization) and not _trainable_model(node) and super().match(node)


class RemoveNopBatchNormalizationUnlessTrainable(RemoveNopBatchNormalization):
    """Upstream's removal of a normalization layer that does nothing (scale 1, bias 0), except in a trainable model, where
    its scale and bias are trained and so can become something."""

    def match(self, node):
        return isinstance(node, BatchNormalization) and not _trainable_model(node) and super().match(node)


# activations that hls4ml converts but whose forward kernel is ours (nnet_utils/nnet_activation_extra.h): upstream has none
EXTRA_ACTIVATIONS = ('gelu', 'silu')
EXTRA_ACTIVATION_HEADER = 'nnet_utils/nnet_activation_extra.h'


class TrainableActivationFunctionTemplate(ActivationFunctionTemplate):
    """Upstream's call of an activation, plus the include of our forward kernels for GELU and swish in a trainable model.

    The call itself is upstream's (``nnet::gelu<...>``, ``nnet::silu<...>``); the kernels it names are ours. Any other
    activation, and any model that is not trainable, is as upstream writes it."""

    def __init__(self):
        FunctionCallTemplate.__init__(
            self, (Activation, HardActivation), include_header=ActivationFunctionTemplate().include_header
        )
        self.template = ActivationFunctionTemplate().template

    def transform(self, model, node):
        result = super().transform(model, node)
        if node.get_attr('activation') in EXTRA_ACTIVATIONS and _trainable_model(node):
            node.set_attr('include_header', [*node.get_attr('include_header'), EXTRA_ACTIVATION_HEADER])
        return result


# the stream kernel of Dot, whose forward hls4ml has for arrays only (nnet_utils/nnet_merge_extra.h)
EXTRA_MERGE_HEADER = 'nnet_utils/nnet_merge_extra.h'


class TrainableMergeFunctionTemplate(MergeFunctionTemplate):
    """Upstream's call of a merge, plus the include of our stream kernel for Dot in a trainable model.

    The call itself is upstream's (``nnet::dot1d<...>``); with streams, the kernel it names is ours. Any other merge, and any
    model that is not trainable, is as upstream writes it."""

    def __init__(self):
        FunctionCallTemplate.__init__(self, (Merge, Concatenate, Dot), include_header=MergeFunctionTemplate().include_header)
        self.template = MergeFunctionTemplate().template

    def transform(self, model, node):
        result = super().transform(model, node)
        if isinstance(node, Dot) and _trainable_model(node):
            node.set_attr('include_header', [*node.get_attr('include_header'), EXTRA_MERGE_HEADER])
        return result


class RecordEinsumBias(OptimizerPass):
    """Remember the shape of the Keras bias of an EinsumDense layer (None: the layer has none).

    hls4ml turns the bias into one value for every element of the output (the Keras bias broadcast and laid out like the
    output of the Dense kernels) and, without a bias, into zeros: afterwards the shape of the parameter, and whether there is
    one, can no longer be told. The backward kernel needs both: the elements that stand for one parameter move together."""

    name = 'record_einsum_bias'

    def match(self, node):
        return isinstance(node, EinsumDense) and 'train_bias_shape' not in node.attributes and _trainable_model(node)

    def transform(self, model, node):
        bias = node.attributes.get('bias_data')
        node.set_attr('train_bias_shape', None if bias is None else tuple(bias.shape))
        return False


# the stream forward of EinsumDense, which hls4ml has for arrays only (nnet_utils/nnet_einsum_dense_stream.h)
EXTRA_EINSUM_HEADER = 'nnet_utils/nnet_einsum_dense_stream.h'


class TrainableEinsumDenseConfigTemplate(EinsumDenseConfigTemplate):
    """Upstream's config of EinsumDense, which it refuses to write for io_stream, in a trainable model with io_stream.

    The refusal is the one assertion of the template (the config has nothing else that depends on the io type but its
    ``io_type`` member): it is written as for io_parallel and the member is set to io_stream. Everything else is as upstream
    writes it, and this class takes the place of upstream's pass in the flows (REPLACED_PASSES) because that one stops at its
    assertion."""

    def format(self, node):
        config = node.model.config
        if config.get_config_value('IOType') != 'io_stream' or not _trainable_model(node):
            return super().format(node)
        config.config['IOType'] = 'io_parallel'
        try:
            text = super().format(node)
        finally:
            config.config['IOType'] = 'io_stream'
        return text.replace('nnet::io_parallel', 'nnet::io_stream')


class TrainableEinsumDenseFunctionTemplate(EinsumDenseFunctionTemplate):
    """Upstream's call of EinsumDense, plus the include of our stream forward in a trainable model."""

    def __init__(self):
        FunctionCallTemplate.__init__(self, EinsumDense, include_header=EinsumDenseFunctionTemplate().include_header)
        self.template = EinsumDenseFunctionTemplate().template

    def transform(self, model, node):
        result = super().transform(model, node)
        if _trainable_model(node):
            node.set_attr('include_header', [*node.get_attr('include_header'), EXTRA_EINSUM_HEADER])
        return result


# upstream pass name -> (the pass of this plugin that takes its place in the flows, its class)
REPLACED_PASSES = {
    'fuse_batch_normalization': ('trainable:fuse_batch_normalization', FuseBatchNormalizationUnlessTrainable),
    'remove_nop_batch_normalization': (
        'trainable:remove_nop_batch_normalization',
        RemoveNopBatchNormalizationUnlessTrainable,
    ),
    'qkeras_factorize_alpha': ('trainable:qkeras_factorize_alpha', FactorizeAlphaForTraining),
    # the stock template stops at its assertion before a pass that runs after it could write the layer: it is replaced
    'vivado:einsumdense_config_template': ('trainable:einsumdense_config_template', TrainableEinsumDenseConfigTemplate),
    'vitis:einsumdense_config_template': ('trainable:einsumdense_config_template', TrainableEinsumDenseConfigTemplate),
}


def add_conversion_passes():
    """Put the passes of this plugin that must see the layers as converted first in the ``convert`` flow (once)."""
    from hls4ml.model.flow.flow import flow_map
    from hls4ml.model.optimizer import get_available_passes, register_pass
    from hls4ml.trainable.quantized import WarnQuantizedTraining

    for pass_class in (KeepDeclaredWidths, ApplySoftmaxTablePrecisions, WarnQuantizedTraining, RecordEinsumBias):
        name = f'trainable:{pass_class.name}'
        if name not in get_available_passes():
            register_pass(name, pass_class)
        if name not in flow_map['convert'].optimizers:
            flow_map['convert'].optimizers.insert(0, name)


def replace_upstream_passes():
    """Put the passes of ``REPLACED_PASSES`` in the place of the upstream passes in every flow that has them (once)."""
    from hls4ml.model.flow.flow import DynamicFlow, flow_map
    from hls4ml.model.optimizer import get_available_passes, register_pass

    for upstream, (name, pass_class) in REPLACED_PASSES.items():
        if name not in get_available_passes():
            register_pass(name, pass_class)
        for flow in flow_map.values():
            if upstream not in flow.optimizers:
                continue
            if isinstance(flow, DynamicFlow):  # a view of the registered passes (the templates): its list is made anew
                flow._remove_optimizer(upstream)
                flow._add_optimizer(name)
            else:
                flow.optimizers[flow.optimizers.index(upstream)] = name
