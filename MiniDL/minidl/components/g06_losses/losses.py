"""G06 回归与分类损失函数。"""

import numpy as np
from .classification import ConfigurableCrossEntropy


class MSE:
    def forward(self, inputs, *, attrs):
        """计算元素平均的均方误差标量。

        参数 inputs=(prediction, target)：两个同形状且非空的 NumPy 数组；attrs 恒为 {}。
        形状不一致或为空时抛 ValueError。
        返回 (outputs, cache)：outputs=(loss,) 为标量；cache 记录 prediction、target 等反向信息。
        """
        # TODO(G06)
        prediction = np.asarray(inputs[0], dtype=float)
        target = np.asarray(inputs[1], dtype=float)
        if prediction.shape != target.shape or prediction.size == 0:
            raise ValueError("MSE expects two same-shape, non-empty arrays")
        diff = prediction - target
        loss = np.float64(np.mean(diff * diff))
        cache = {"diff": diff, "size": diff.size}
        return (loss,), cache

    def backward(self, cache, output_grads):
        """MSE 的向量—雅可比积（两路梯度）。

        参数 cache：forward 返回的缓存；output_grads=(dloss,) 与输出一一对应（标量种子）。
        返回 (dprediction, dtarget)：二者与输入同形状且符号相反；
        不得原地修改传入的梯度数组。
        """
        # TODO(G06)
        seed = np.asarray(output_grads[0], dtype=float)
        if seed.size != 1:
            raise ValueError("MSE output seed must be a scalar")
        scale = float(seed.reshape(()))
        dprediction = scale * 2.0 * cache["diff"] / cache["size"]
        dtarget = -dprediction
        return dprediction, dtarget


class CrossEntropy(ConfigurableCrossEntropy):
    pass
