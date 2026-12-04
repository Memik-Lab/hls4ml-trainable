"""How the generated top function calls the kernel of each loss (a registry; a loss row adds its entry here)."""

# loss name -> (header of its kernel, function(context) -> statements that compute `loss` and the gradient of the target)
LOSS_CALLS = {}

# feature row that adds the kernel of a loss that is configurable but has none yet (none at the moment)
LOSS_ROWS = {}

# what a loss needs of the output layer of the model (checked by validate.py before anything is written):
#   'plain'            any output but a softmax (the softmax is only fused with the losses of probabilities)
#   'softmax'          a softmax output, fused with the loss: the gradient is written for the layer that feeds the softmax
#   'softmax-or-plain' a softmax output (fused) or any other output (the gradient of the loss with respect to it)
#   'sigmoid'          a sigmoid output (an Activation), fused with the loss like the softmax
#   'logits'           any output but a softmax or a sigmoid: the loss takes the sigmoid of the output itself
LOSS_OUTPUT = {}

# how the label of a loss is given: 'dense' (one value per output) or 'sparse' (the index of the class, one number)
LOSS_LABELS = {}


def loss_call(name, include, output='plain', labels='dense'):
    def register(function):
        LOSS_CALLS[name] = (include, function)
        LOSS_OUTPUT[name] = output
        LOSS_LABELS[name] = labels
        return function

    return register


@loss_call('mse', include='losses/mse.h')
def mse_call(context):
    return [f'losses::mse<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});']


@loss_call('categorical_crossentropy', include='losses/categorical_crossentropy.h', output='softmax')
def categorical_crossentropy_call(context):
    """The loss reads the probabilities (the output of the softmax) and writes the gradient for the logits layer."""
    return [f'losses::categorical_crossentropy<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});']


@loss_call('mae', include='losses/mae.h')
def mae_call(context):
    return [f'losses::mae<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});']


@loss_call('mape', include='losses/mape.h')
def mape_call(context):
    return [f'losses::mape<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});']


@loss_call('msle', include='losses/msle.h')
def msle_call(context):
    return [f'losses::msle<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});']


@loss_call('kl_divergence', include='losses/kldivergence.h', output='softmax-or-plain')
def kl_divergence_call(context):
    """On a softmax output the loss reads the probabilities and writes the gradient for the logits layer (fused)."""
    function = 'kl_divergence_softmax' if context.endpoint.fused_softmax else 'kl_divergence'
    return [f'losses::{function}<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});']


@loss_call('cosine_similarity', include='losses/cosine_similarity.h')
def cosine_similarity_call(context):
    return [f'losses::cosine_similarity<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});']


@loss_call('sparse_categorical_crossentropy', include='losses/categorical_crossentropy.h', output='softmax', labels='sparse')
def sparse_categorical_crossentropy_call(context):
    return [
        f'losses::sparse_categorical_crossentropy<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});'
    ]


@loss_call('categorical_focal_crossentropy', include='losses/categorical_crossentropy.h', output='softmax')
def categorical_focal_crossentropy_call(context):
    return [
        f'losses::categorical_focal_crossentropy<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});'
    ]


def _binary_call(function):
    def call(context):
        return [f'losses::{function}<loss_config>({context.prediction}, truth, loss, {context.loss_gradient});']

    return call


for _name, _output in (
    ('binary_crossentropy', 'sigmoid'),
    ('binary_focal_crossentropy', 'sigmoid'),
    ('binary_crossentropy_from_logits', 'logits'),
    ('binary_focal_crossentropy_from_logits', 'logits'),
):
    loss_call(_name, include='losses/binary_crossentropy.h', output=_output)(_binary_call(_name))
