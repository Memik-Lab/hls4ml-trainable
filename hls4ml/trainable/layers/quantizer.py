"""FixedPointQuantizer, the layer upstream makes of an HGQ2 input or output quantizer: the gradient passes unchanged.

HGQ2's activation quantizers wrap (overflow mode WRAP) and their gradient is 1 everywhere, measured with hgq2 0.2.0. A
quantizer that saturates has no gradient outside its range, which this backward would not give: it is refused when the
project is written (``check_quantizers`` in ``validate.py``).
"""

from hls4ml.trainable.kinds import BackwardKind, register


@register
class FixedPointQuantizerKind(BackwardKind):
    name = 'fixed_point_quantizer'
    classes = ('FixedPointQuantizer',)
    identity = True
