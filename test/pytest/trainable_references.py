"""Keras reference models for the layers whose trained parameters are not Keras' own."""

import keras
import numpy as np


@keras.saving.register_keras_serializable(package='trainable_tests')
class FoldedBatchNorm(keras.layers.Layer):
    """Batch normalization in inference mode with its statistics folded in: y = scale * x + bias per channel (last axis).

    This is what hls4ml's BatchNormalization computes and trains: scale and bias are the parameters, the moving mean and
    variance are not there any more."""

    def build(self, input_shape):
        self.scale = self.add_weight(shape=(input_shape[-1],), initializer='ones', name='scale')
        self.bias = self.add_weight(shape=(input_shape[-1],), initializer='zeros', name='bias')

    def call(self, x, training=None, mask=None):  # the arguments of BatchNormalization.call, which clone_model passes on
        return x * self.scale + self.bias


def fold_batch_normalization(model, seed=0, dtype=None):
    """A copy of a Keras model whose BatchNormalization layers are FoldedBatchNorm, with the same outputs in inference mode.

    The statistics of the BatchNormalization layers of ``model`` are set first (random, from ``seed``) so that scale and bias
    are not the trivial 1 and 0; the same values go to the model that hls4ml converts. Returns the folded copy, in ``dtype``
    (e.g. 'float64': an oracle that does not add the rounding of float32 to what a fixed-point firmware computes)."""
    rng = np.random.default_rng(seed)
    folded_values = {}
    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            n = layer.gamma.shape[0]
            gamma, beta = rng.uniform(0.5, 1.5, n), rng.uniform(-0.3, 0.3, n)
            mean, variance = rng.uniform(-0.5, 0.5, n), rng.uniform(0.5, 2.0, n)
            layer.set_weights([gamma, beta, mean, variance])
            # from the stored (float32) weights and by the same expressions as hls4ml (layers.py, BatchNormalization), so
            # that the reference holds the very values hls4ml converts
            gamma, beta, mean, variance = layer.get_weights()
            scale = gamma / np.sqrt(variance + layer.epsilon)
            folded_values[layer.name] = [scale, beta - scale * mean]

    def replace(layer):
        if isinstance(layer, keras.layers.BatchNormalization):
            return FoldedBatchNorm(name=layer.name, dtype=dtype)
        config = layer.get_config()
        if dtype:
            config['dtype'] = dtype
        return layer.__class__.from_config(config)

    folded = keras.models.clone_model(model, clone_function=replace)
    for source, target in zip(model.layers, folded.layers):
        target.set_weights(folded_values[source.name] if source.name in folded_values else source.get_weights())
    return folded
