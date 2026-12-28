"""G16 批量矩阵乘与广播归约。"""

import numpy as np
from ..g02_arithmetic.arithmetic import sum_to_shape


class BroadcastMatmul:
    def forward(self, inputs, *, attrs):
        """按 NumPy matmul 规则广播批前缀并做矩阵乘。

        参数 inputs=(A, B)：各至少二维的 NumPy 数组，按 matmul 规则广播批前缀；attrs 恒为 {}。
        返回 (outputs, cache)：outputs=(Y,)；cache 记录 A、B 原形状等信息，
        不得原地修改输入。
        """
        # TODO(G16)
        a, b = inputs
        a = np.asarray(a)
        b = np.asarray(b)
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("BroadcastMatmul expects inputs with at least two dimensions")
        if a.shape[-1] != b.shape[-2]:
            raise ValueError("BroadcastMatmul inner dimensions do not match")
        y = np.matmul(a, b)
        return (y,), (a, b, a.shape, b.shape)

    def backward(self, cache, output_grads):
        """BroadcastMatmul 的向量—雅可比积（广播梯度归约）。

        参数 cache：forward 返回的缓存；output_grads=(dY,) 与输出一一对应。
        返回 (dA, dB)：形状归约回 A、B 各自原始形状（不保留广播新增轴，
        可用 sum_to_shape 汇总）；不得原地修改传入的梯度数组。
        """
        # TODO(G16)
        a, b, a_shape, b_shape = cache
        (dy,) = output_grads
        dy = np.asarray(dy)
        da = np.matmul(dy, np.swapaxes(b, -1, -2))
        db = np.matmul(np.swapaxes(a, -1, -2), dy)
        return (sum_to_shape(da, a_shape), sum_to_shape(db, b_shape))
