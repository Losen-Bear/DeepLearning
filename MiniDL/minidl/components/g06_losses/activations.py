"""G06 数值稳定激活函数及 VJP 反向。"""

import numpy as np


def sigmoid(x):
    """计算数值稳定的逐元素 sigmoid。

    参数 x：NumPy 数组。返回同形状数组；
    极大正/负输入时结果也必须有限且正确（按正负分支分别计算）。
    """
    # TODO(G06)
    x = np.asarray(x, dtype=float)
    exp = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + exp), exp / (1.0 + exp))


class Activation:
    def __init__(self, kind):
        """构造激活算子并校验类型。

        参数 kind：字符串，仅接受 relu/sigmoid/tanh/softmax，其他取值抛 ValueError。
        保存该配置供 forward/backward 使用。
        """
        # TODO(G06)
        if kind not in {"relu", "sigmoid", "tanh", "softmax"}:
            raise ValueError(f"Unsupported activation: {kind!r}")
        self.kind = kind

    def forward(self, inputs, *, attrs):
        """计算激活前向输出。

        参数 inputs=(x,)：单个 NumPy 数组；attrs：softmax 用 axis 指定归一化轴，默认 -1。
        返回 (outputs, cache)：outputs=(y,) 与 x 同形状；softmax 沿 axis 归一化，
        cache 记录输出（或输入）等反向所需信息，不得原地修改输入。
        """
        # TODO(G06)
        x = np.asarray(inputs[0], dtype=float)
        axis = attrs.get("axis", -1) if attrs else -1
        if self.kind == "relu":
            y = np.maximum(x, 0.0)
        elif self.kind == "sigmoid":
            y = sigmoid(x)
        elif self.kind == "tanh":
            y = np.tanh(x)
        else:
            shifted = x - np.max(x, axis=axis, keepdims=True)
            exp = np.exp(shifted)
            y = exp / np.sum(exp, axis=axis, keepdims=True)
        cache = {"x": x, "y": y, "axis": axis}
        return (y,), cache

    def backward(self, cache, output_grads):
        """Activation 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx,)：与 x 同形状；softmax 反向必须包含该轴内不同元素之间的耦合，
        ReLU 在 x=0 处采用零导数；不得原地修改传入的梯度数组。
        """
        # TODO(G06)
        dy = np.asarray(output_grads[0], dtype=float)
        x, y = cache["x"], cache["y"]
        if self.kind == "relu":
            dx = dy * (x > 0)
        elif self.kind == "sigmoid":
            dx = dy * y * (1.0 - y)
        elif self.kind == "tanh":
            dx = dy * (1.0 - y * y)
        else:
            axis = cache["axis"]
            dx = y * (dy - np.sum(dy * y, axis=axis, keepdims=True))
        return (dx,)
