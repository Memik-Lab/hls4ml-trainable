"""GRU and LSTM: backward through time and the batch-end update (autograd/gru_backprop*.h, lstm_backprop*.h).

The kernels run the forward of the sample again with the pieces of upstream's own cell, so that what they differentiate is
what the forward computed, bit for bit; they follow the latency strategy and Keras' sigmoid and tanh activations."""

from hls4ml.trainable.kinds import BackwardKind, UnsupportedLayer, register
from hls4ml.trainable.optimizer_types import rule_cpp


class RecurrentKind(BackwardKind):
    """What a GRU and an LSTM have in common: the checks and the call of the kernel."""

    kernel = None  # the name of the kernel: nnet::<kernel>_backpass
    includes_header = None

    def check_options(self, layer):
        strategy = str(layer.get_attr('strategy', 'latency')).lower()
        if strategy != 'latency':
            raise UnsupportedLayer(
                f'the {strategy} strategy has another forward cell ({self.name}_resource) whose arithmetic the backward '
                'kernel does not mirror: use the latency strategy'
            )
        for key, wanted, why in (
            ('direction', 'forward', 'a backward pass over time is not supported'),
            ('time_major', False, 'time-major input is not supported'),
            ('return_state', False, 'returning the state is not supported'),
            ('pass_initial_states', False, 'initial states are not supported'),
        ):
            if layer.get_attr(key, wanted) != wanted:
                raise UnsupportedLayer(f'{key}={layer.get_attr(key)!r}: {why}')

    def check(self, layer):
        self.check_options(layer)
        if layer.get_attr('activation') != 'tanh' or layer.get_attr('recurrent_activation') != 'sigmoid':
            raise UnsupportedLayer(
                f'activations {layer.get_attr("activation")!r} and {layer.get_attr("recurrent_activation")!r}: the backward '
                'kernel differentiates tanh and sigmoid'
            )

    def config_members(self, layer, context):
        # the state is held in the result type of the layer, as the forward holds it (the scalar of a packet in io_stream)
        return [f'typedef autograd::scalar_of<{layer.get_output_variable().type.name}>::type state_t;']

    def weights(self, layer):
        return [layer.get_weights(name).name for name in ('weight', 'recurrent_weight', 'bias', 'recurrent_bias')]

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        arguments = ', '.join(self.weights(layer))
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {arguments}, apply_update, hyper'
        return [f'nnet::{self.kernel}_backpass{context.suffix}<train_config{layer.index}>({arguments});']


@register
class GRUKind(RecurrentKind):
    name = 'gru'
    classes = ('GRU',)
    kernel = 'gru'
    includes = ('autograd/gru_backprop.h',)
    stream_includes = ('autograd/gru_backprop_stream.h',)


@register
class LSTMKind(RecurrentKind):
    name = 'lstm'
    classes = ('LSTM',)
    kernel = 'lstm'
    includes = ('autograd/lstm_backprop.h',)
    stream_includes = ('autograd/lstm_backprop_stream.h',)


# the activations of a SimpleRNN that hls4ml's cell offers, by the number the kernel's derivative is selected with
SIMPLE_RNN_ACTIVATIONS = {'tanh': 0, 'sigmoid': 1, 'relu': 2, 'linear': 3}


@register
class SimpleRNNKind(RecurrentKind):
    """SimpleRNN: h = act(W x + b + U h_prev); Keras has no recurrent bias, so hls4ml's is zeros that stay."""

    name = 'simple_rnn'
    classes = ('SimpleRNN',)
    kernel = 'simple_rnn'
    includes = ('autograd/simple_rnn_backprop.h',)
    stream_includes = ('autograd/simple_rnn_backprop_stream.h',)

    def check(self, layer):
        self.check_options(layer)
        if layer.get_attr('activation') not in SIMPLE_RNN_ACTIVATIONS:
            raise UnsupportedLayer(
                f'activation {layer.get_attr("activation")!r}: the backward kernel differentiates '
                f'{sorted(SIMPLE_RNN_ACTIVATIONS)}'
            )

    def config_members(self, layer, context):
        number = SIMPLE_RNN_ACTIVATIONS[layer.get_attr('activation')]
        return [*super().config_members(layer, context), f'static const int rnn_activation = {number};']


@register
class BidirectionalKind(BackwardKind):
    """Bidirectional of two GRU or two LSTM layers with concatenated outputs: the backward of each cell on the sequence
    and on the reversed sequence (autograd/bidirectional_backprop.h). io_parallel only: hls4ml has no stream forward."""

    name = 'bidirectional'
    classes = ('Bidirectional',)
    includes = ('autograd/bidirectional_backprop.h',)
    cell_kinds = {'GRU': 0, 'LSTM': 1}

    def check(self, layer):
        if layer.model.config.get_config_value('IOType') == 'io_stream':
            raise UnsupportedLayer(
                'hls4ml has no io_stream forward kernel for Bidirectional (its nnet::bidirectional_stack takes arrays), '
                'so a project with the layer in io_stream does not compile; use io_parallel'
            )
        strategy = str(layer.get_attr('strategy', 'latency')).lower()
        if strategy != 'latency':
            raise UnsupportedLayer(f'the {strategy} strategy has another forward cell: use the latency strategy')
        for key, wanted, why in (
            ('time_major', False, 'time-major input is not supported'),
            ('return_state', False, 'returning the state is not supported'),
            ('pass_initial_states', False, 'initial states are not supported'),
            ('merge_mode', 'concat', 'the kernel concatenates the two outputs (hls4ml has no other merge)'),
        ):
            if layer.get_attr(key, wanted) != wanted:
                raise UnsupportedLayer(f'{key}={layer.get_attr(key)!r}: {why}')
        for direction in ('forward', 'backward'):
            if layer.get_attr(f'{direction}_class_name') not in self.cell_kinds:
                raise UnsupportedLayer(f'{direction} cell {layer.get_attr(f"{direction}_class_name")!r}: GRU and LSTM only')
            if (
                layer.get_attr(f'{direction}_activation') != 'tanh'
                or layer.get_attr(f'{direction}_recurrent_activation') != 'sigmoid'
            ):
                raise UnsupportedLayer(
                    f'{direction} cell activations {layer.get_attr(f"{direction}_activation")!r} and '
                    f'{layer.get_attr(f"{direction}_recurrent_activation")!r}: the backward kernel differentiates tanh and '
                    'sigmoid'
                )

    def config_members(self, layer, context):
        """The two cells as nested configs (hls4ml's FORWARD_CONFIG and BACKWARD_CONFIG with what the kernels read)."""
        types = layer.get_attr('training_types')
        sources = [context.walk.source(layer, i) for i in range(len(layer.inputs))]
        needs_input_grad = any(source.name in context.plan.needed for source in sources)
        state = f'autograd::scalar_of<{layer.get_output_variable().type.name}>::type'
        n_out = layer.get_attr('n_out')
        members = [
            f'typedef {state} state_t;',
            f'static const int forward_kind = {self.cell_kinds[layer.get_attr("forward_class_name")]};',
            f'static const int backward_kind = {self.cell_kinds[layer.get_attr("backward_class_name")]};',
        ]
        for direction in ('forward', 'backward'):
            cell = f'config{layer.index}_{direction}'
            members += [
                f'struct {direction}_t : {cell} {{',
                f'    static const unsigned n_sequence = config{layer.index}::n_sequence;',
                f'    static const unsigned n_sequence_out = config{layer.index}::n_sequence_out;',
                f'    typedef {state} state_t;',
                f'    typedef {types["grad"].name} grad_t;',
                f'    typedef {types["grad_accum"].name} grad_accum_t;',
                f'    typedef {types["opt_m"].name} opt_m_t;',
                f'    typedef {types["opt_v"].name} opt_v_t;',
                f'    typedef {rule_cpp(context.training.optimizer)} rule_t;',
                f'    static const bool trained = {str(bool(layer.get_attr("trainable"))).lower()};',
                f'    static const bool needs_input_grad = {str(needs_input_grad).lower()};',
                '    static const unsigned batch_log2 = TRAIN_BATCH_LOG2;',
                '};',
            ]
        assert n_out == layer.get_attr('forward_n_states') + layer.get_attr('backward_n_states')
        return members

    def backward_call(self, layer, context):
        walk = context.walk
        grad_in = walk.grad_in(layer) or walk.none
        names = [
            layer.get_weights(f'{direction}_{part}').name
            for direction in ('forward', 'backward')
            for part in ('weight', 'recurrent_weight', 'bias', 'recurrent_bias')
        ]
        arguments = f'{walk.grad_out(layer)}, {grad_in}, {context.saved(layer, 0)}, {", ".join(names)}, apply_update, hyper'
        return [f'nnet::bidirectional_backpass<train_config{layer.index}>({arguments});']
