"""G09 固定池化与展平兼容操作。"""

import math

import numpy as np

from .general_pool import GeneralPool2d


class Pool2d(GeneralPool2d):
    def __init__(self, kind):
        """构造固定 2×2 窗口、步长 2 的便捷池化算子。

        参数 kind：'max' 或 'avg'，其他取值抛 ValueError；kernel/stride 固定为 2，
        复用通用池化语义。
        """
        # TODO(G09)
        super().__init__(kind, (2, 2), (2, 2))


class Flatten:
    def forward(self, inputs, *, attrs):
        """把输入展平为 (N, -1)。

        参数 inputs=(x,)：单个 NumPy 数组；attrs 恒为 {}。
        返回 (outputs, cache)：outputs=(flat,)，保留批量维、其余维展平；
        cache 记录 x 原始形状，不得原地修改输入。
        """
        # TODO(G09)
        (x,) = inputs
        x = np.asarray(x)
        if x.ndim < 1:
            raise ValueError("Flatten expects at least one dimension")
        cache = {"x_shape": x.shape}
        return (x.reshape(x.shape[0], -1),), cache

    def backward(self, cache, output_grads):
        """Flatten 的向量—雅可比积：恢复原始形状。

        参数 cache：forward 返回的缓存；output_grads=(dflat,) 与输出一一对应。
        返回 (dx,)：reshape 回该次 forward 记录的 x 原始形状；不得原地修改传入的梯度数组。
        """
        # TODO(G09)
        (dflat,) = output_grads
        return (np.asarray(dflat).reshape(cache["x_shape"]),)
