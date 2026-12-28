"""G04 Gather 索引与重复索引梯度累加。"""

import numpy as np


class Gather:
    def forward(self, inputs, *, attrs):
        """按 attrs.axis（默认 0）用整数编号收集输入元素。

        参数 inputs=(x, ids)：x 为 NumPy 数组；ids 为一维非负整数编号，不得越界；attrs：axis 默认 0。
        返回 (outputs, cache)：outputs=(y,)，结果等价于 np.take；
        cache 记录 x 形状、ids、axis 等信息，不得原地修改输入。
        """
        # TODO(G04)
        x = np.asarray(inputs[0])
        ids = np.asarray(inputs[1])
        if ids.ndim != 1:
            raise ValueError("Gather expects a 1-D integer index array")
        if ids.size and ids.dtype.kind not in "iu":
            raise ValueError("Gather indices must be integers")
        axis = int(attrs.get("axis", 0)) % x.ndim
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= x.shape[axis]):
            raise ValueError("Gather index out of bounds")
        output = np.take(x, ids, axis=axis)
        cache = {"shape": x.shape, "ids": np.array(ids, copy=True), "axis": axis}
        return (output,), cache

    def backward(self, cache, output_grads):
        """Gather 的向量—雅可比积：梯度散射回原数组，重复编号累加。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx, None)：dx 形状等于原 x 且重复 ids 位置的贡献累加；
        ids 为整数编号不求导，对应位置返回 None；不得原地修改传入的梯度数组。
        """
        # TODO(G04)
        dy = np.asarray(output_grads[0])
        d_x = np.zeros(cache["shape"], dtype=dy.dtype)
        index = [slice(None)] * len(cache["shape"])
        index[cache["axis"]] = cache["ids"]
        np.add.at(d_x, tuple(index), dy)
        return d_x, None
