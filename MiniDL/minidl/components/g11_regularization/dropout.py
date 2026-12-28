"""G11 反向缩放 dropout，逐次生成掩码。"""

import math

import numpy as np


class Dropout:
    def __init__(self, p, rng):
        """构造 Dropout 并校验超参数。

        参数 p：丢弃概率，必须是 [0,1) 的有限数值，违规抛 ValueError；
        rng：提供 random(shape) 的随机源（固定随机源便于测试）。
        """
        # TODO(G11)
        try:
            probability = float(p)
        except (TypeError, ValueError):
            raise ValueError("p must be a finite number in [0, 1)")
        if not math.isfinite(probability) or probability < 0 or probability >= 1:
            raise ValueError("p must be a finite number in [0, 1)")
        self.p = probability
        self.rng = rng

    def forward(self, inputs, *, attrs):
        """按 inverted dropout 语义做前向。

        参数 inputs=(x,)：单个 NumPy 数组；attrs：training 默认 True。
        训练时以概率 1-p 保留并缩放（除以 1-p）；推理或 p=0 时为恒等映射。
        返回 (outputs, cache)：outputs=(y,) 与 x 同形状；cache 保存本次前向的掩码，
        多次前向的缓存相互独立；不得原地修改输入。
        """
        # TODO(G11)
        (x,) = inputs
        x = np.asarray(x)
        training = True if attrs is None else attrs.get("training", True)
        if not training or self.p == 0.0:
            return (x.copy(),), {"mask": None, "scale": 1.0}
        mask = np.asarray(self.rng.random(x.shape)) >= self.p
        scale = 1.0 / (1.0 - self.p)
        return (x * mask * scale,), {"mask": mask, "scale": scale}

    def backward(self, cache, output_grads):
        """Dropout 的向量—雅可比积：复用本次前向掩码。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx,)：与 x 同形状，按 cache 中的本次掩码缩放，不重新抽样；
        不得原地修改传入的梯度数组。
        """
        # TODO(G11)
        (dy,) = output_grads
        dy = np.asarray(dy)
        mask = cache["mask"]
        if mask is None:
            return (dy.copy(),)
        return (dy * mask * cache["scale"],)
