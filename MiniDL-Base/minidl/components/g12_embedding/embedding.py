"""G12 嵌入查表与重复索引梯度累加。"""

import numpy as np


class Embedding:
    def __init__(self, padding_idx=None):
        """构造 Embedding 算子并校验 padding 编号。

        参数 padding_idx：可选的填充编号，默认 None；非法 padding 编号抛 ValueError。
        设置后该编号的输出为零、对应权重行梯度为零。
        """
        # TODO(G12)
        if padding_idx is not None:
            if isinstance(padding_idx, bool) or not isinstance(
                padding_idx, (int, np.integer)
            ):
                raise ValueError("padding_idx must be a non-negative integer")
            if padding_idx < 0:
                raise ValueError("padding_idx must be a non-negative integer")
            padding_idx = int(padding_idx)
        self.padding_idx = padding_idx

    def forward(self, inputs, *, attrs):
        """按整数编号查表得到词向量。

        参数 inputs=(ids, weight)：ids 为任意形状的合法非负整数数组，weight 为 (V,D)；
        attrs 恒为 {}。索引类型/越界、权重形状或 padding 编号非法时抛 ValueError。
        返回 (outputs, cache)：outputs=(vectors,)，形状 ids.shape+(D,)，为独立查表结果
        （修改输出不得影响词表）；padding_idx 对应输出为零；cache 记录 ids 等反向信息。
        """
        # TODO(G12)
        ids, weight = inputs
        ids = np.asarray(ids)
        weight = np.asarray(weight)
        if ids.dtype.kind not in "iu":
            raise ValueError("ids must be an integer array")
        if weight.ndim != 2:
            raise ValueError("weight must have shape (V, D)")
        vocab_size = weight.shape[0]
        if ids.size:
            if np.any(ids < 0) or np.any(ids >= vocab_size):
                raise ValueError("ids contain out-of-range indices")
        if self.padding_idx is not None and self.padding_idx >= vocab_size:
            raise ValueError("padding_idx is out of range for the weight table")

        vectors = weight[ids].copy()
        if self.padding_idx is not None:
            vectors = np.where(ids[..., None] == self.padding_idx, 0, vectors)
        cache = (ids.copy(), weight.shape, self.padding_idx)
        return (vectors,), cache

    def backward(self, cache, output_grads):
        """Embedding 的向量—雅可比积：梯度散射回权重表。

        参数 cache：forward 返回的缓存；output_grads=(dvectors,) 与输出一一对应。
        返回 (None, dweight)：ids 不求导，对应位置为 None；dweight 形状 (V,D)，
        重复编号的梯度相加，padding_idx 对应权重行梯度为零；不得原地修改传入的梯度数组。
        """
        # TODO(G12)
        ids, weight_shape, padding_idx = cache
        (dvectors,) = output_grads
        dvectors = np.asarray(dvectors)
        dweight = np.zeros(weight_shape, dtype=dvectors.dtype)
        np.add.at(dweight, ids.reshape(-1), dvectors.reshape(-1, weight_shape[1]))
        if padding_idx is not None:
            dweight[padding_idx] = 0
        return None, dweight
