"""G04 矩阵乘与归约算子：前向计算与反向梯度还原。"""

import numpy as np


class Matmul2d:
    def forward(self, inputs, *, attrs):
        """计算二维矩阵乘 A @ B。

        参数 inputs=(A, B)：均为二维 NumPy 数组，形状 (M,K) 与 (K,N)；attrs 恒为 {}。
        非二维输入抛 ValueError。
        返回 (outputs, cache)：outputs=(Y,)，Y 形状 (M,N)；cache 记录 A、B 等反向信息。
        """
        # TODO(G04)
        a, b = inputs
        a = np.asarray(a)
        b = np.asarray(b)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("Matmul2d expects two 2-D inputs")
        if a.shape[1] != b.shape[0]:
            raise ValueError("inner dimensions of Matmul2d do not match")
        cache = {"a": a, "b": b}
        return (np.matmul(a, b),), cache

    def backward(self, cache, output_grads):
        """Matmul2d 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dY,) 与输出一一对应、形状 (M,N)。
        返回 (dA, dB)：形状分别为 (M,K)、(K,N)，与原输入一致；
        不得原地修改传入的梯度数组。
        """
        # TODO(G04)
        dy = np.asarray(output_grads[0])
        a, b = cache["a"], cache["b"]
        d_a = np.matmul(dy, b.T)
        d_b = np.matmul(a.T, dy)
        return np.array(d_a, copy=True), np.array(d_b, copy=True)


class Reduction:
    def __init__(self, kind):
        """构造归约算子并校验方式。

        参数 kind：字符串，仅接受 sum/mean，其他取值抛 ValueError。
        保存该配置供 forward/backward 使用。
        """
        # TODO(G04)
        if kind not in ("sum", "mean"):
            raise ValueError("Reduction kind must be 'sum' or 'mean'")
        self.kind = kind

    def forward(self, inputs, *, attrs):
        """沿 attrs.axis 对输入做 sum/mean 归约。

        参数 inputs=(x,)：单个 NumPy 数组；attrs：axis（None、单轴或轴元组，默认 None）、
        keepdims（默认 False）。输出与 NumPy 对应归约一致；mean 不接受空输入。
        返回 (outputs, cache)：outputs=(y,)；cache 记录 x 形状与归约配置。
        """
        # TODO(G04)
        x = np.asarray(inputs[0])
        axis = attrs.get("axis", None)
        keepdims = bool(attrs.get("keepdims", False))
        if isinstance(axis, list):
            axis = tuple(axis)
        if self.kind == "mean" and x.size == 0:
            raise ValueError("mean of an empty input is undefined")
        output = getattr(np, self.kind)(x, axis=axis, keepdims=keepdims)
        cache = {"shape": x.shape, "axis": axis, "keepdims": keepdims}
        return (output,), cache

    def backward(self, cache, output_grads):
        """Reduction 的向量—雅可比积：把归约梯度广播回原形状。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应（含 keepdims 情形）。
        返回 (dx,)：dx 形状等于原输入 x；mean 需按元素数缩放；
        不得原地修改传入的梯度数组。
        """
        # TODO(G04)
        dy = np.asarray(output_grads[0])
        shape = cache["shape"]
        ndim = len(shape)
        if cache["axis"] is None:
            axes = tuple(range(ndim))
        elif isinstance(cache["axis"], (int, np.integer)):
            axes = (int(cache["axis"]) % ndim,)
        else:
            axes = tuple(int(axis) % ndim for axis in cache["axis"])

        if not cache["keepdims"]:
            reshaped = [1] * ndim
            for index in range(ndim):
                if index not in axes:
                    reshaped[index] = shape[index]
            dy = dy.reshape(reshaped)

        d_x = np.array(np.broadcast_to(dy, shape), copy=True)
        if self.kind == "mean":
            count = 1
            for axis in axes:
                count *= shape[axis]
            d_x = d_x / count
        return (d_x,)
