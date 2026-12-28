"""G05 全连接层的 NumPy 前向和局部反向。"""

import numpy as np


class LinearOp:
    def forward(self, inputs, *, attrs):
        """计算全连接前向 y = x @ W.T + b。

        参数 inputs=(x, weight, bias)：x 为 (B,D) 或 (B,T,D) 的 NumPy 数组，
        weight 为 (O,D)，bias 为 (O,)；attrs 恒为 {}。每个位置共用同一份权重和偏置，
        输出保留 x 前缀维并把最后一维替换为 O。
        返回 (outputs, cache)：outputs=(y,)；cache 记录 x、weight 等反向信息。
        """
        # G05：支持 (B,D) 和 (B,T,D) 输入。每个位置共用同一份权重和偏置。
        # TODO(G05)
        x, weight, bias = inputs
        x = np.asarray(x)
        weight = np.asarray(weight)
        bias = np.asarray(bias)
        if x.ndim < 2 or weight.ndim != 2 or bias.ndim != 1:
            raise ValueError("Linear expects x (...,D), weight (O,D) and bias (O,)")
        if x.shape[-1] != weight.shape[1] or bias.shape[0] != weight.shape[0]:
            raise ValueError(
                f"Shape mismatch: x{tuple(x.shape)} weight{tuple(weight.shape)} "
                f"bias{tuple(bias.shape)}"
            )
        leading = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])
        y_flat = x_flat @ weight.T + bias
        y = y_flat.reshape(*leading, weight.shape[0])
        cache = {
            "x_shape": x.shape,
            "x_flat": x_flat,
            "weight": weight,
            "out_shape": y.shape,
        }
        return (y,), cache

    def backward(self, cache, output_grads):
        """LinearOp 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx, dweight, dbias)：dx 保留 x 原形状，参数梯度汇总全部样本与时间位置；
        不得原地修改传入的梯度数组。
        """
        # G05：反向返回 (dx,dW,db)。参数梯度需汇总批次和时间轴，
        # 输入梯度则保留输入的原形状。
        # TODO(G05)
        dy = np.array(output_grads[0], dtype=float, copy=True)
        dy_flat = dy.reshape(-1, cache["out_shape"][-1])
        weight = cache["weight"]
        dx_flat = dy_flat @ weight
        dx = dx_flat.reshape(cache["x_shape"])
        dweight = dy_flat.T @ cache["x_flat"]
        dbias = dy_flat.sum(axis=0)
        return dx, dweight, dbias
