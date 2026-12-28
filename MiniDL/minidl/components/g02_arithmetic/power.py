"""G02 正底数幂运算及双操作数梯度。"""

import numpy as np
from .arithmetic import sum_to_shape


class Power:
    def forward(self, inputs, *, attrs):
        """计算正底数幂 base ** exponent 的前向输出。

        参数 inputs=(base, exponent)：两个 NumPy 浮点数组，允许指数广播；attrs 恒为 {}。
        base 所有元素必须严格大于零，否则抛 ValueError。
        返回 (outputs, cache)：outputs=(y,)，y 为逐元素幂结果；cache 保存 base、exponent 等
        反向所需信息，不得原地修改输入。
        """
        # TODO(G02)
        base, exponent = inputs
        base = np.asarray(base)
        exponent = np.asarray(exponent)
        if not np.all(base > 0):
            raise ValueError("Power base must be strictly positive")
        y = np.power(base, exponent)
        return (y,), (base, exponent, y)

    def backward(self, cache, output_grads):
        """计算正底数幂的向量—雅可比积（两路梯度）。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dbase, dexponent)：与 inputs 等长，形状分别回到 base、exponent 原形状
        （广播部分用 sum_to_shape 汇总）；不得原地修改传入的梯度数组。
        """
        # TODO(G02)
        base, exponent, y = cache
        (dy,) = output_grads
        dy = np.asarray(dy)
        dbase = dy * exponent * np.power(base, exponent - 1.0)
        dexponent = dy * y * np.log(base)
        return (
            sum_to_shape(dbase, base.shape),
            sum_to_shape(dexponent, exponent.shape),
        )
