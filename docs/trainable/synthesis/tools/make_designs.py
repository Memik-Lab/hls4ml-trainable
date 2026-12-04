"""Write the Vitis HLS projects of the synthesis baseline: designs x precisions x (inference-only, training).

    python make_designs.py --out RUNS/projects [design ...]
    python make_designs.py --out RUNS/projects-fitlat-b864 --fitting 864 --strategy Latency [design ...]

Designs: mnist_mlp, jets_mlp, grid_cnn (default: all three). Per design and precision (p16: fixed<16,6> for
everything, the gradients and the optimizer state included; w8: weights fixed<8,3>, the rest fixed<16,6>) it writes
``<design>-<precision>-infer`` (hls4ml's own project of the model) and ``<design>-<precision>-train`` (the training
project: the top ``train_step_top`` and three tops with the flags fixed, ``forward``, ``noupdate`` and ``update``,
which the tool measures separately).

``--fitting BUDGET`` chooses a ReuseFactor for every Dense and Conv2D layer: the smallest ones that need at most
BUDGET multipliers (weights divided by the factor, summed over the layers); the log of the choice is written to
``design.json``. ``--strategy`` is the strategy of that configuration (under Resource, training covers Dense and Conv2D
layers: ``../resource-training.md``), ``--table-size`` the softmax table (plugin default 1024), ``--clock`` the target in ns. The hls4ml
package that writes the projects is the one of this checkout (``--checkout`` to use another); its commit is written to
``checkout.json``. Nothing here runs a tool."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

PART = 'xczu7ev-ffvc1156-2-e'
PRECISIONS = {
    'p16': {'default': 'fixed<16,6>', 'weight': None},  # 16 bits everywhere: weights, activations, accumulators, gradients
    'w8': {'default': 'fixed<16,6>', 'weight': 'fixed<8,3>'},  # 8-bit weights, 16 bits for the rest
}
OPTIMIZER = {'name': 'SGD', 'learning_rate': 2**-5}
BATCH = 4
VARIANTS = {'forward': (False, False), 'noupdate': (True, False), 'update': (True, True)}  # (train, apply_update)

# the loader of the test bench is guarded in the generated header; the stub keeps projects written before the guard compiling
STUB = (
    '#ifdef __SYNTHESIS__\n'
    'namespace nnet {\n'
    'template <class T, int N> void load_weights_from_txt(T *, const char *) {}\n'
    '} // namespace nnet\n'
    '#endif\n'
)
TRAIN_TCL = """# csynth of the training step (written by make_designs.py, from hls4ml's own build_prj.tcl)
set tcldir [file dirname [file normalize [info script]]]
cd $tcldir
source project.tcl
open_project -reset train_prj
set_top train_step_top
add_files firmware/train_top.cpp -cflags "-std=c++14 -I$tcldir/firmware"
open_solution -reset "solution1"
catch {config_array_partition -maximum_size $maximum_size}
config_compile -name_max_length 80
set_part $part
config_schedule -enable_dsp_full_reg=false
create_clock -period $clock_period -name default
set_clock_uncertainty $clock_uncertainty default
csynth_design
exit
"""
INFER_OPT = """array set opt {
    reset      1
    csim       0
    synth      1
    cosim      0
    validation 0
    export     0
    vsynth     0
    fifo_opt   0
    pnr        0
}
"""


def mnist_mlp(layers, keras):
    return keras.Sequential(
        [
            keras.Input((784,)),
            layers.Dense(128, activation='relu', name='dense1'),
            layers.Dense(10, name='dense2'),
            layers.Activation('softmax', name='probs'),
        ]
    )


def jets_mlp(layers, keras):
    return keras.Sequential(
        [
            keras.Input((16,)),
            layers.Dense(64, activation='relu', name='dense1'),
            layers.Dense(32, activation='relu', name='dense2'),
            layers.Dense(32, activation='relu', name='dense3'),
            layers.Dense(5, name='dense4'),
            layers.Activation('softmax', name='probs'),
        ]
    )


def grid_cnn(layers, keras):
    """The CNN of the grid test networks (``cnn`` of the tests), with the Keras default initialisers."""
    return keras.Sequential(
        [
            keras.Input((7, 7, 2)),
            layers.Conv2D(3, 3, padding='same', name='conv1'),
            layers.Activation('relu', name='relu1'),
            layers.MaxPooling2D(2, name='maxpool'),
            layers.Conv2D(4, 3, padding='same', name='conv2'),
            layers.Activation('relu', name='relu2'),
            layers.AveragePooling2D(2, padding='same', name='avgpool'),
            layers.Flatten(name='flatten'),
            layers.Dense(3, name='output'),
            layers.Activation('softmax', name='probs'),
        ]
    )


DESIGNS = {'mnist_mlp': mnist_mlp, 'jets_mlp': jets_mlp, 'grid_cnn': grid_cnn}


def multiplier_layers(model, layers):
    """[(layer name, n_in, n_out)]: the multiplication each Dense or Conv2D layer repeats (n_in inputs per output value,
    n_out output values per position); its weights number n_in * n_out."""
    found = []
    for layer in model.layers:
        if isinstance(layer, layers.Dense):
            found.append((layer.name, int(layer.kernel.shape[0]), int(layer.kernel.shape[1])))
        elif isinstance(layer, layers.Conv2D):
            kh, kw, cin, cout = (int(d) for d in layer.kernel.shape)
            found.append((layer.name, kh * kw * cin, cout))
    return found


def choose_reuse_factors(model, layers, budget):
    """The smallest ReuseFactor of each layer such that the layers need at most ``budget`` multipliers together: start at
    1 everywhere and, while over the budget, move the layer with the most multipliers to its next valid factor (hls4ml's
    own list for the Resource strategy). Returns ({layer: factor}, the log of the choice)."""
    from hls4ml.backends import get_backend

    backend = get_backend('Vitis')
    table = {
        name: (n_in, n_out, sorted(backend.get_valid_reuse_factors(n_in, n_out)))
        for name, n_in, n_out in multiplier_layers(model, layers)
    }
    index = dict.fromkeys(table, 0)
    log = []
    while True:
        multipliers = {name: table[name][0] * table[name][1] // table[name][2][index[name]] for name in table}
        total = sum(multipliers.values())
        log.append({'reuse': {name: table[name][2][index[name]] for name in table}, 'multipliers': total})
        movable = [name for name in table if index[name] + 1 < len(table[name][2])]
        if total <= budget or not movable:
            break
        index[max(movable, key=lambda name: multipliers[name])] += 1
    return {name: table[name][2][index[name]] for name in table}, log


def split_arguments(arguments):
    """The parameters of a C++ function, split at the commas outside brackets and angle brackets."""
    parts, depth, current = [], 0, ''
    for char in arguments:
        if char in '<([':
            depth += 1
        elif char in '>)]':
            depth -= 1
        if char == ',' and depth == 0:
            parts.append(current.strip())
            current = ''
        else:
            current += char
    return [*parts, current.strip()] if current.strip() else parts


def flag(name, train, update):
    """The argument of ``train_step`` for the parameter ``name`` in a top with the flags fixed."""
    if name == 'train':
        return 'true' if train else 'false'
    if name == 'apply_update':
        return 'true' if update else 'false'
    return name


def write_train_tops(project):
    """firmware/train_top*.cpp and the tcl files: non-inline top functions with the signature of ``train_step`` (it is
    inline in its header), the full one and the three with the flags fixed."""
    header = (project / 'firmware' / 'training' / 'trainable_top.h').read_text()
    arguments = split_arguments(re.search(r'inline void train_step\((.*?)\)\s*\{', header, re.S).group(1))
    names = [re.search(r'(\w+)\s*(\[[^\]]*\])?\s*$', argument).group(1) for argument in arguments]
    prelude = (
        f'// Written by make_designs.py: a top function of the training synthesis.\n{STUB}'
        '#include "training/trainable_top.h"\n\n'
    )
    tops = {'': (arguments, ', '.join(names))}
    kept = [a for a in arguments if not re.search(r'\b(train|apply_update)\s*$', a)]
    for variant, (train, update) in VARIANTS.items():
        tops[variant] = (kept, ', '.join(flag(name, train, update) for name in names))
    for variant, (parameters, call) in tops.items():
        suffix = f'_{variant}' if variant else ''
        body = f'{prelude}void train_step_top{suffix}({", ".join(parameters)}) {{\n    train_step({call});\n}}\n'
        (project / 'firmware' / f'train_top{suffix}.cpp').write_text(body)
        tcl = TRAIN_TCL
        if variant:
            tcl = (
                tcl.replace('open_project -reset train_prj', f'open_project -reset {variant}_prj')
                .replace('set_top train_step_top', f'set_top train_step_top{suffix}')
                .replace('firmware/train_top.cpp', f'firmware/train_top{suffix}.cpp')
            )
        (project / f'train_csynth{suffix}.tcl').write_text(tcl)


def make(args, design, precision_name, kind):
    import keras
    from keras import layers

    import hls4ml
    from hls4ml.trainable import config as tcfg

    precision = PRECISIONS[precision_name]
    keras.utils.set_random_seed(0)
    model = DESIGNS[design](layers, keras)
    project = Path(args.out) / f'{design}-{precision_name}-{kind}'
    common = {'granularity': 'model', 'backend': 'Vitis', 'default_precision': precision['default']}
    if kind == 'train':
        config = tcfg.config_from_keras_model(
            model, optimizer=OPTIMIZER, loss='categorical_crossentropy', batch_size=BATCH, **common
        )
    else:
        config = hls4ml.utils.config_from_keras_model(model, default_reuse_factor=1, **common)
    config.setdefault('LayerName', {})
    if args.table_size is not None:
        config['LayerName'].setdefault('probs', {})['TableSize'] = args.table_size
    chosen, choice_log = None, None
    if args.fitting is not None:
        chosen, choice_log = choose_reuse_factors(model, layers, args.fitting)
        config['Model']['Strategy'] = args.strategy
        for name, factor in chosen.items():
            config['LayerName'].setdefault(name, {})['ReuseFactor'] = factor
    if precision['weight'] is not None:
        for layer in model.layers:
            if isinstance(layer, (layers.Dense, layers.Conv2D)):
                config['LayerName'].setdefault(layer.name, {}).setdefault('Precision', {})['weight'] = precision['weight']
    started = time.time()
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        backend='Vitis',
        io_type='io_parallel',
        part=PART,
        output_dir=str(project),
        clock_period=args.clock,
    )
    converted = time.time()
    hls_model.write()
    written = time.time()
    if kind == 'train':
        write_train_tops(project)
        (project / 'run.tcl').write_text('train_csynth.tcl')
        top = 'train_step_top'
    else:
        (project / 'build_opt.tcl').write_text(INFER_OPT)
        (project / 'run.tcl').write_text('build_prj.tcl')
        top = 'myproject'
    record = {
        'design': design,
        'precision': precision_name,
        'precision_settings': precision,
        'kind': kind,
        'top': top,
        'part': PART,
        'clock_ns': args.clock,
        'io_type': 'io_parallel',
        'softmax_table_size': args.table_size or 1024,
        'reuse_factor': chosen or 1,
        'strategy': args.strategy if chosen else 'Latency',
        'configuration': 'fitting' if chosen else 'plugin defaults',
        'fitting': {'multiplier_budget': args.fitting, 'choice': choice_log} if chosen else None,
        'optimizer': OPTIMIZER if kind == 'train' else None,
        'loss': 'categorical_crossentropy' if kind == 'train' else None,
        'parameters': int(model.count_params()),
        'generation': {
            'convert_seconds': round(converted - started, 1),
            'write_seconds': round(written - converted, 1),
            'load_average': list(os.getloadavg()),
        },
    }
    (project / 'design.json').write_text(json.dumps(record, indent=1))
    print('wrote', project, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('designs', nargs='*', choices=list(DESIGNS))
    parser.add_argument('--out', required=True, help='folder for the projects')
    parser.add_argument('--fitting', type=int, default=None, help='multiplier budget of the forward layers')
    parser.add_argument(
        '--strategy', default='Resource', choices=['Latency', 'Resource'], help='of the fitting configuration'
    )
    parser.add_argument('--table-size', type=int, default=None, help='entries of the softmax tables (default 1024)')
    parser.add_argument('--clock', type=float, default=5.0, help='target clock period in ns')
    parser.add_argument(
        '--checkout', default=str(Path(__file__).resolve().parents[4]), help='the tree whose hls4ml writes the projects'
    )
    args = parser.parse_args()

    warnings.simplefilter('ignore')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    sys.path.insert(0, args.checkout)  # the hls4ml of the checkout, not another that the environment may name first
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(['git', '-C', args.checkout, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    (out / 'checkout.json').write_text(json.dumps({'commit': commit}))
    for design in args.designs or list(DESIGNS):
        for precision_name in PRECISIONS:
            for kind in ('infer', 'train'):
                make(args, design, precision_name, kind)


if __name__ == '__main__':
    main()
