"""INF-WRITER-TOP-P and -S: firmware/training/trainable_top.h, the training step of a project.

``train_step`` is the stock forward chain of the model (the variable definitions and the layer calls that upstream's writer
puts in ``myproject()``, taken from the same layer attributes), followed by the loss and, when ``train`` is set, the
backward walk: the kernels of the layers on the gradient path in reverse order, each reading the gradient of its output
and writing the gradient of its input (``walk.py``); at the last sample of a batch (``apply_update``) the kernels hand their
averaged gradients to the optimizer. With ``train`` false it is a forward pass that reports the loss and touches nothing.

io_parallel and io_stream have the same signature: flat arrays of scalars in (``train_in_t``) and out (``train_out_t``).
In io_stream the forward chain runs on the stock streams; the tensors the backward kernels need are cloned
(``nnet::clone_stream``: one copy goes on to the next layer, one waits in a FIFO) and read back into flat arrays after the
forward pass, and the gradients between the kernels are streams of packets (see ``autograd/stream_adapter.h``).

The outputs and gradients of the layers are local arrays of ``train_step``. When their bytes are above
``STATIC_STORAGE_BYTES`` (half of the default stack of a Linux process) they are declared ``static``, because the stack
would not hold them; ``Model.StaticStorage`` forces it either way. Below the threshold the code is the same as without
the rule.
"""

import re

from hls4ml.trainable.emit import Context, _guard, training_dir
from hls4ml.trainable.loss_calls import LOSS_CALLS
from hls4ml.trainable.writer import training_step

STATIC_STORAGE_BYTES = 4 * 1024 * 1024
# a declaration that owns its storage: 'type name[size]' (not a reference that aliases another array, not a stream)
_ARRAY = re.compile(r'[\w:<>]+ \w+\[[^\]]+\]')


def _stored(declaration, static):
    return f'static {declaration}' if static and _ARRAY.fullmatch(declaration) else declaration


def _element_bytes(element):
    """The host's size of one value: an ap_fixed or ap_int of up to 64 bits lives in one 64-bit word."""
    return 8 * ((element.precision.width + 63) // 64)


def array_bytes(context, model):
    """The bytes of the local arrays that ``train_step`` declares: what its frame needs on the stack."""
    walk = context.walk
    if context.stream:  # the streams are on the heap: the arrays are the saved tensors and the gradient of the loss
        saved = [context.variable(name) for name in context.saved_roots()]
        target = walk.target
        loss_gradient = target.get_output_variable().size() * _element_bytes(target.get_attr('training_types')['grad'])
        return loss_gradient + sum(variable.size() * _element_bytes(variable.type) for variable in saved)
    arguments = [*model.get_input_variables(), *model.get_output_variables()]
    total = 0
    for layer in model.get_layers():
        for variable in layer.get_variables():
            definition = None if variable in arguments else variable.definition_cpp()
            if definition is not None and _ARRAY.fullmatch(definition):
                total += variable.size() * _element_bytes(variable.type)
    for layer in walk.holders():
        arrays = 1 + len(walk.fan_in(layer))
        total += arrays * layer.get_output_variable().size() * _element_bytes(layer.get_attr('training_types')['grad'])
    return total


def _token(name):
    return re.compile(rf'(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])')


def _packets(variable):
    """Number of packets of a stream variable."""
    atype = variable.type
    width = atype.n_elem // atype.n_pack if getattr(atype, 'unpack', False) else atype.n_elem * atype.n_pack
    return variable.size() // width


def _functions(layer):
    functions = layer.get_attr('function_cpp', None)
    if not functions:
        return []
    return functions if isinstance(functions, (list, set)) else [functions]


def forward_lines(writer, model, static=False):
    """io_parallel: the forward chain, as upstream's writer writes it into myproject(): arrays, then the layer calls."""
    inputs, outputs = model.get_input_variables(), model.get_output_variables()
    lines = []
    for layer in model.get_layers():
        for var in layer.get_variables():
            if var in inputs or var in outputs:
                continue
            definition = var.definition_cpp()
            if definition is not None:
                lines.append(f'    {_stored(definition, static)};')
                if var.pragma:
                    lines.append(f'    {writer._make_array_pragma(var)}')
    for layer in model.get_layers():
        functions = _functions(layer)
        lines += [f'    {function}' + (f' // {layer.name}' if len(functions) == 1 else '') for function in functions]
    return lines


def _is_alias(definition):
    """A definition that names another array (a Reshape's output) and owns no storage."""
    return re.match(r'auto\s*&', definition) is not None


def pipelined_forward(writer, model, static=False):
    """io_parallel: the forward chain as its own function, written the way upstream writes ``myproject()`` (one pipelined
    function: the tool places the registers between the layers where the clock needs them), and what ``train_step`` keeps.

    Returns (the lines of ``train_forward``, the lines that go into ``train_step``: the arrays and the call), or None when a
    variable has a definition that is neither an array nor an alias (the chain then stays inline). The arrays are the
    parameters of the function, so the backward pass reads the very arrays the forward pass wrote.
    """
    inputs, outputs = model.get_input_variables(), model.get_output_variables()
    arrays, aliases, pragmas = [], [], []
    for layer in model.get_layers():
        for var in layer.get_variables():
            if var in inputs or var in outputs:
                continue
            definition = var.definition_cpp()
            if definition is None:
                continue
            if _is_alias(definition):
                aliases.append(f'    {definition};')
            elif _ARRAY.fullmatch(definition):
                arrays.append((var.name, definition))
            else:
                return None
            if var.pragma:
                pragmas.append(f'    {writer._make_array_pragma(var)}')
    arguments = [var.definition_cpp(as_reference=True) for var in (*inputs, *outputs)]
    parameters = [*arguments, *(definition for _, definition in arrays)]
    names = [var.name for var in (*inputs, *outputs)] + [name for name, _ in arrays]
    calls = []
    for layer in model.get_layers():
        functions = _functions(layer)
        calls += [f'    {function}' + (f' // {layer.name}' if len(functions) == 1 else '') for function in functions]
    function = [
        '// The forward chain of train_step as one pipelined function, as upstream writes myproject(): with the layers',
        '// as modules called one after the other the tool chains the end of a layer, the next one and its start in one',
        '// state and misses the clock; pipelined it places a register where the clock needs it. Same arithmetic.',
        'inline void train_forward(' + ', '.join(parameters) + ') {',
        '    #pragma HLS PIPELINE',
        *[f'    #pragma HLS ARRAY_PARTITION variable={name} complete dim=0' for name in names],
        *aliases,
        *calls,
        '}',
        '',
    ]
    local = [
        *[f'    {_stored(definition, static)};' for _, definition in arrays],
        *aliases,
        *pragmas,
        f'    train_forward({", ".join(names)});',
    ]
    return function, local


# the layers whose module takes cycles and registers its result itself; the others (an activation, pooling, softmax, add,
# normalization) have no latency of their own: their output is the end of a combinational path
HEAVY_CALLS = re.compile(r'nnet::(dense|conv|depthwise|pointwise|separable|lstm|gru|multiheadattention|layernorm)', re.I)
_CALL = re.compile(r'^(\s*)(nnet::\w+)<(.*)>\(([^()]*)\);(.*)$')
_PARAMETER = re.compile(r'([\w:<>]+) (\w+)\[([^\]]+)\]')


def registered_forward(writer, model, static=False):
    """io_parallel: the forward chain of ``forward_lines`` with every call of a light layer (HEAVY_CALLS names the others)
    made through a function of its own with a latency of at least one cycle, so that the output of the layer is registered
    and the end of the layer before, the layer and the start of the next are not chained in one state (the tool puts the
    dense output, a ReLU and the next dense start in one state otherwise: 7.8 ns where every module meets 3.6 ns).

    Returns (the lines of the functions, the lines of ``train_step``'s forward part). The call is the stock one, inside the
    function: the arithmetic is the same.
    """
    lines = forward_lines(writer, model, static)
    shapes = {}
    for var in (*model.get_input_variables(), *model.get_output_variables()):
        found = _PARAMETER.search(var.definition_cpp(as_reference=True))
        if found:
            shapes[found.group(2)] = (found.group(1), found.group(3))
    for line in lines:
        found = _PARAMETER.fullmatch(line.strip().removeprefix('static ').rstrip(';'))
        if found:
            shapes[found.group(2)] = (found.group(1), found.group(3))
    for line in lines:  # an alias (the output of a Reshape) is the array it names
        found = re.fullmatch(r'\s*auto\s*&\s*(\w+)\s*=\s*(\w+);', line)
        if found and found.group(2) in shapes:
            shapes[found.group(1)] = shapes[found.group(2)]
    helpers, body = [], []
    for line in lines:
        call = _CALL.match(line)
        arguments = [a.strip() for a in call.group(4).split(',')] if call else []
        if not call or HEAVY_CALLS.match(call.group(2)) or not arguments or any(a not in shapes for a in arguments):
            body.append(line)
            continue
        name = f'train_register_{len([h for h in helpers if h.startswith("inline void")])}'
        parameters = ', '.join(f'{shapes[a][0]} {a}[{shapes[a][1]}]' for a in arguments)
        helpers += [
            f'inline void {name}({parameters}) {{',
            '    #pragma HLS INLINE off',
            '    #pragma HLS LATENCY min=1',
            *[f'    #pragma HLS ARRAY_PARTITION variable={a} complete dim=0' for a in arguments],
            f'    {call.group(2)}<{call.group(3)}>({", ".join(arguments)});',
            '}',
            '',
        ]
        body.append(f'{call.group(1)}{name}({", ".join(arguments)});{call.group(5)}')
    return helpers, body


def stream_forward_lines(writer, model, context, static=False):
    """io_stream: the stock forward chain on streams, with the tensors the backward pass needs cloned (STREAM-SAVE-ACT).

    Returns the lines before the loss: the forward chain, then the reading of the saved tensors and of the output into
    flat arrays. The cloned stream ``V`` is consumed by ``nnet::clone_stream`` into ``V_fwd`` (what the next layers read)
    and ``V_save`` (a FIFO deep enough for the whole tensor, read back after the forward pass).
    """
    inputs, outputs = model.get_input_variables(), model.get_output_variables()
    roots = context.saved_roots()  # tensor names
    producers = context.walk.producers
    variables = {name: context.variable(name) for name in roots}
    rewrites = {name: _token(variables[name].name) for name in roots}

    def rewrite(text, layer):
        for name, pattern in rewrites.items():
            if producers[name] is not layer:  # the producer writes the original stream, everyone else reads the clone
                text = pattern.sub(f'{variables[name].name}_fwd', text)
        return text

    lines = []
    # the clones are declared first: an alias (the output of a Reshape) may be defined from one of them
    for name in roots:
        var = variables[name]
        saved = f'autograd::scalar_of<{var.type.name}>::type saved_{var.name}[{var.size()}]'
        lines += [
            f'    hls::stream<{var.type.name}> {var.name}_fwd("{var.name}_fwd");',
            f'    #pragma HLS STREAM variable={var.name}_fwd depth=1',
            f'    hls::stream<{var.type.name}> {var.name}_save("{var.name}_save");',
            f'    #pragma HLS STREAM variable={var.name}_save depth={_packets(var)}',
            f'    {_stored(saved, static)};',
        ]
    for layer in model.get_layers():
        for var in layer.get_variables():
            if var in inputs:
                continue
            definition = var.definition_cpp()
            if definition is not None:
                lines.append(f'    {rewrite(definition, layer)};')
                if var.pragma:
                    lines.append(f'    {rewrite(writer._make_array_pragma(var), layer)}')
    for var in inputs:
        lines += [f'    {var.definition_cpp()};', f'    autograd::array_to_stream<{var.size()}>(x_in, {var.name});']
    for layer in model.get_layers():
        functions = _functions(layer)
        lines += [
            f'    {rewrite(function, layer)}' + (f' // {layer.name}' if len(functions) == 1 else '')
            for function in functions
        ]
        for name in roots:
            if producers[name] is layer:
                var = variables[name]
                clone = f'nnet::clone_stream<{var.type.name}, {var.type.name}, {var.size()}>'
                lines.append(f'    {clone}({var.name}, {var.name}_fwd, {var.name}_save);')
    for name in roots:
        var = variables[name]
        lines.append(f'    autograd::stream_to_array<{var.size()}>({var.name}_save, saved_{var.name});')
    for var in outputs:
        lines.append(f'    autograd::stream_to_array<{var.size()}>({var.name}, prediction);')
    return lines


def gradient_declarations(context, static=False):
    """One gradient per layer that has one (array or stream of packets), and one per consumer of a layer with several."""
    walk, lines = context.walk, []
    for layer in walk.holders():
        size = layer.get_output_variable().size()
        types = layer.get_attr('training_types')
        names = [walk.grad_out(layer), *walk.fan_in(layer)]
        if context.stream:
            packet = f'{types["grad"].name[: -len("_t")]}_pkt_t'
            lines += [f'    hls::stream<{packet}> {name}("{name}");' for name in names]
        else:
            declarations = [f'{types["grad"].name} {name}[{size}]' for name in names]
            lines += [f'    {_stored(declaration, static)};' for declaration in declarations]
    if context.stream:
        lines.append('    autograd::NullStream no_gradient;')
    return lines


def sum_lines(context, layer):
    """The gradient of a layer with several consumers: the sum of what they sent, formed in its accumulator type."""
    walk = context.walk
    arrays = walk.fan_in(layer)
    if not arrays:
        return []
    types = layer.get_attr('training_types')
    size = layer.get_output_variable().size()
    if context.stream:
        return [
            f'        autograd::sum_streams<{size}, {types["grad_accum"].name}>('
            f'{walk.grad_out(layer)}, {", ".join(arrays)});'
        ]
    adds = ' '.join(f'sum += {array}[k];' for array in arrays)
    return [
        f'        for (int k = 0; k < {size}; k++) {{',
        f'            {types["grad_accum"].name} sum = 0;',
        f'            {adds}',
        f'            {walk.grad_out(layer)}[k] = {types["grad"].name}(sum);',
        '        }',
    ]


def backward_lines(context):
    walk = context.walk
    lines = []
    for step in walk.steps:
        if step.mode != 'kernel':
            continue
        layer = step.layer
        lines.append(f'        // {layer.name}')
        lines += sum_lines(context, layer)
        lines += [f'        {statement}' for statement in step.kind.backward_call(layer, context)]
    return lines


@training_step
def write_top(writer, model, training):
    """firmware/training/trainable_top.h with train_step()."""
    context = Context(model, training, writer.backward_plan, writer.loss_endpoint)
    loss_include, loss_statements = LOSS_CALLS[context.endpoint.loss]
    steps = [step for step in context.walk.steps if step.mode == 'kernel']
    kernel_headers = [
        header for step in steps for header in (step.kind.stream_includes if context.stream else step.kind.includes)
    ]
    headers = ['defines.h', 'parameters.h', 'nnet_utils/nnet_helpers.h']
    headers += ['training/trainable_defines.h', 'training/trainable_parameters.h', 'training/trainable_weights.h']
    if context.stream:
        headers += ['nnet_utils/nnet_stream.h', 'autograd/stream_adapter.h']
    headers += [loss_include, *dict.fromkeys(kernel_headers)]
    inputs, outputs = model.get_input_variables(), model.get_output_variables()
    if context.stream:
        arguments = [f'train_in_t x_in[{inputs[0].size()}]', 'const loss_config::truth_t truth[loss_config::n_truth]']
        arguments += [f'train_out_t prediction[{outputs[0].size()}]']
    else:
        arguments = [var.definition_cpp(as_reference=True) for var in inputs]
        arguments += ['const loss_config::truth_t truth[loss_config::n_truth]']
        arguments += [var.definition_cpp(as_reference=True) for var in outputs]
    arguments += [
        'loss_config::loss_t &loss',
        'bool train',
        'bool apply_update',
        'const autograd::Hyper<opt_scalar_t> &hyper',
    ]
    walk = context.walk
    static, storage_note = training.static_storage, []
    if static == 'auto':
        static = array_bytes(context, model) > STATIC_STORAGE_BYTES
    if static:
        size = array_bytes(context, model)
        storage_note = [f'    // static storage: the local arrays of a step ({size} bytes) are static (Model.StaticStorage)']
    loss_lines = [f'    {statement}' for statement in loss_statements(context)]
    to_stream = None  # io_stream: the gradient enters the backward walk as a stream, only when there is a backward pass
    if context.stream:
        target = walk.target
        size = target.get_output_variable().size()
        grad_type = target.get_attr('training_types')['grad'].name
        loss_gradient = f'{grad_type} {context.loss_gradient}[{size}]'
        loss_lines = [f'    {_stored(loss_gradient, static)};', *loss_lines]
        to_stream = f'        autograd::array_to_stream<{size}>({context.loss_gradient}, {walk.grad_out(target)});'
    split = None
    if not context.stream and training.forward_style == 'pipelined':
        split = pipelined_forward(writer, model, static)
    elif not context.stream and training.forward_style == 'registered':
        split = registered_forward(writer, model, static)
    if context.stream:
        forward = stream_forward_lines(writer, model, context, static)
    else:
        forward = split[1] if split else forward_lines(writer, model, static)
    lines = [
        '// Generated by the trainable writer. One training step on one sample: forward, loss and, if train is set,',
        '// backward; with apply_update the kernels also update their weights (last sample of a batch).',
        *[f'#include "{header}"' for header in headers],
        '',
        *(split[0] if split else []),
        'inline void train_step(' + ',\n                       '.join(arguments) + ') {',
        *storage_note,
        *forward,
        '',
        *gradient_declarations(context, static),
        *loss_lines,
        '    if (train) {',
        *([to_stream] if to_stream else []),
        *backward_lines(context),
        '    }',
        '}',
    ]
    (training_dir(model) / 'trainable_top.h').write_text(_guard('TRAINABLE_TOP_H_', '\n'.join(lines) + '\n'))
