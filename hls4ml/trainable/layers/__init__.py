"""One module per layer type; importing the package registers every backward kind (see ``hls4ml.trainable.kinds``)."""

import importlib
import pkgutil


def load_all():
    """Import every module of this package; safe to call repeatedly."""
    for module in pkgutil.iter_modules(__path__):
        importlib.import_module(f'{__name__}.{module.name}')
