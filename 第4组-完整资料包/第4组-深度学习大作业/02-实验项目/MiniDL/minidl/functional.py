"""Public differentiable functions. Every local rule is a course component."""

import numpy as np
from .runtime import Tensor, apply
from .components.g02_arithmetic.arithmetic import BinaryOp
from .components.g04_matrix.shape_ops import Reshape, Transpose, Join, Split, SliceTime
from .components.g04_matrix.linear_algebra import Reduction
from .components.g06_losses.activations import Activation
from .components.g06_losses.losses import MSE
from .components.g06_losses.classification import ConfigurableCrossEntropy
from .components.g16_attention_ops.broadcast_matmul import BroadcastMatmul


def add(a, b):
    return apply(BinaryOp("add"), a, b)[0]


def sub(a, b):
    return apply(BinaryOp("sub"), a, b)[0]


def mul(a, b):
    return apply(BinaryOp("mul"), a, b)[0]


def div(a, b):
    return apply(BinaryOp("div"), a, b)[0]


def matmul(a, b):
    return apply(BroadcastMatmul(), a, b)[0]


def reshape(x, shape):
    return apply(Reshape(), x, shape=shape)[0]


def transpose(x, axes):
    return apply(Transpose(), x, axes=axes)[0]


def sum(x, axis=None, keepdims=False):
    return apply(Reduction("sum"), x, axis=axis, keepdims=keepdims)[0]


def mean(x, axis=None, keepdims=False):
    return apply(Reduction("mean"), x, axis=axis, keepdims=keepdims)[0]


def stack(xs, axis=0):
    return apply(Join("stack"), *xs, axis=axis)[0]


def concat(xs, axis=0):
    return apply(Join("concat"), *xs, axis=axis)[0]


def split(x, sections, axis=-1):
    return apply(Split(), x, sections=sections, axis=axis)


def slice_time(x, t):
    return apply(SliceTime(), x, time=t)[0]


def relu(x):
    return apply(Activation("relu"), x)[0]


def sigmoid(x):
    return apply(Activation("sigmoid"), x)[0]


def tanh(x):
    return apply(Activation("tanh"), x)[0]


def softmax(x, axis=-1):
    return apply(Activation("softmax"), x, axis=axis)[0]


def mse(x, target):
    return apply(MSE(), x, target)[0]


def cross_entropy(x, labels, reduction="mean", ignore_index=-100):
    return apply(ConfigurableCrossEntropy(reduction, ignore_index), x, labels)[0]


class _Index:
    def forward(self, inputs, *, attrs):
        (x,) = inputs
        key = attrs["key"]
        return (np.asarray(x[key]),), (x.shape, key)

    def backward(self, cache, output_grads):
        shape, key = cache
        dx = np.zeros(shape, dtype=output_grads[0].dtype)
        np.add.at(dx, key, output_grads[0])
        return (dx,)


class _Where:
    def forward(self, inputs, *, attrs):
        mask, a, b = inputs
        return (np.where(mask, a, b),), (mask, a.shape, b.shape)

    def backward(self, cache, output_grads):
        from .components.g02_arithmetic.arithmetic import sum_to_shape

        mask, a, b = cache
        (g,) = output_grads
        return (
            None,
            sum_to_shape(np.where(mask, g, 0), a),
            sum_to_shape(np.where(mask, 0, g), b),
        )


def getitem(x, key):
    return apply(_Index(), x, key=key)[0]


def where(mask, a, b):
    return apply(_Where(), mask, a, b)[0]
