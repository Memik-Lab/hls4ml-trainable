"""Writers of the Vivado and Vitis backends with training.

``TrainableVivadoWriter`` and ``TrainableVitisWriter`` write the project exactly as upstream's writers do, then run the
registered training steps for models whose configuration has ``Model.Trainable``. A model that is not trainable goes through
upstream's ``write_hls`` untouched. The Vitis backend is the Vivado backend plus a few forward kernel overrides and its own
build scripts (all written by ``VitisWriter.write_hls`` before the training steps run); the training kernels are
backend-independent C++ on the same ap_types.
"""

from hls4ml.trainable.backward import plan_backward
from hls4ml.trainable.config import parse_training_config, require_implemented
from hls4ml.trainable.validate import validate_model
from hls4ml.writer.vitis_writer import VitisWriter
from hls4ml.writer.vivado_writer import VivadoWriter

# layers of the plugin that upstream's backends have no kernel for: a model that is not trained cannot be written with them
TRAINING_ONLY_LAYERS = ('MultiHeadAttention',)

# step(writer, model, training) -> None, run in registration order after the stock project is written
TRAINING_STEPS = []


def training_step(step):
    """Decorator registering a function that adds training files to a written project."""
    TRAINING_STEPS.append(step)
    return step


class TrainingWriterMixin:
    """The training part of a writer; the class that follows it in the MRO is the stock writer of the backend."""

    def write_hls(self, model, *args, **kwargs):
        training = parse_training_config(model.config.config['HLSConfig'])
        if not training.trainable:
            for layer in model.get_layers():
                if layer.class_name in TRAINING_ONLY_LAYERS:
                    raise NotImplementedError(
                        f'layer {layer.name!r} is a {layer.class_name}, which hls4ml converts only for the training '
                        'firmware (its forward kernel is part of it): set Model.Trainable in the configuration'
                    )
            return super().write_hls(model, *args, **kwargs)
        # a wrong configuration must fail before a single file is written
        require_implemented(training)
        self.loss_endpoint = validate_model(model, training)
        self.backward_plan = plan_backward(model)
        if kwargs.get('is_multigraph', args[0] if args else False):
            raise NotImplementedError('training firmware for multi-graph projects')
        super().write_hls(model)
        for step in TRAINING_STEPS:
            step(self, model, training)
        self.write_tar(model)  # the archive of the stock writer was made before the training files existed


class TrainableVivadoWriter(TrainingWriterMixin, VivadoWriter):
    pass


class TrainableVitisWriter(TrainingWriterMixin, VitisWriter):
    pass
