"""The training steps that extend a project written by upstream's writer (see ``writer.TRAINING_STEPS``)."""

import shutil
from pathlib import Path

from hls4ml.trainable.writer import training_step

TEMPLATES = Path(__file__).resolve().parent.parent / 'templates' / 'trainable'
# directories of templates/trainable copied verbatim into firmware/ (nnet_utils: forward-side headers of the training
# firmware, next to upstream's own nnet_utils; the names are ours, no upstream header is replaced)
KERNEL_DIRS = ('autograd', 'losses', 'bench', 'nnet_utils')


def firmware_dir(model):
    return Path(model.config.get_output_dir()) / 'firmware'


@training_step
def copy_kernels(writer, model, training):
    """Copy the headers of the training kernels next to upstream's firmware files."""
    for directory in KERNEL_DIRS:
        source = TEMPLATES / directory
        if not source.is_dir():
            continue
        target = firmware_dir(model) / directory
        target.mkdir(parents=True, exist_ok=True)
        for header in sorted(source.glob('*.h')):
            shutil.copyfile(header, target / header.name)
