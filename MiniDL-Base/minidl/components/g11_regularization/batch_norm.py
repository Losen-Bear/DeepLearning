"""G11 二维与 NCHW 批归一化基类实现。"""

import math
from numbers import Integral

import numpy as np


class BatchNorm1d:
    rank = 2

    def __init__(self, features, eps=1e-5, momentum=0.1):
        """构造一维批归一化并初始化运行统计。

        参数 features：通道数 C；eps：数值稳定项，默认 1e-05，必须 >0；
        momentum：运行统计动量，默认 0.1，必须在 [0,1]；违规抛 ValueError。
        running_mean 初始为零、running_var 初始为一（持久缓冲）。
        """
        # TODO(G11)
        if isinstance(features, bool) or not isinstance(features, Integral):
            raise ValueError("features must be a positive integer")
        if features <= 0:
            raise ValueError("features must be a positive integer")
        try:
            eps_value = float(eps)
            momentum_value = float(momentum)
        except (TypeError, ValueError):
            raise ValueError("eps and momentum must be finite numbers")
        if not math.isfinite(eps_value) or eps_value <= 0:
            raise ValueError("eps must be a finite value greater than 0")
        if (
            not math.isfinite(momentum_value)
            or momentum_value < 0
            or momentum_value > 1
        ):
            raise ValueError("momentum must be within [0, 1]")
        self.features = int(features)
        self.eps = eps_value
        self.momentum = momentum_value
        self.running_mean = np.zeros(self.features, dtype=np.float64)
        self.running_var = np.ones(self.features, dtype=np.float64)

    def forward(self, inputs, *, attrs):
        """按 training 标志做批归一化前向。

        参数 inputs=(x, gamma, beta)：x 为 (N,C)，gamma/beta 为 (C,)；
        attrs：training 默认 True。训练用本批均值与总体方差（ddof=0）并按
        (1-momentum)*旧值 + momentum*本批值 更新运行统计；推理用运行统计且不更新。
        归一化输出 y=(x-mean)/sqrt(var+eps)*gamma+beta（eps 加在方差上再开方）。
        返回 (outputs, cache)：outputs=(y,) 保留输入形状；cache 记录归一化所需统计，
        不得原地修改输入。
        """
        # TODO(G11)
        x, gamma, beta = inputs
        x = np.asarray(x)
        gamma = np.asarray(gamma)
        beta = np.asarray(beta)
        channels = self.features
        if x.ndim != self.rank or x.shape[1] != channels:
            raise ValueError("input shape does not match the constructed features")
        if gamma.shape != (channels,) or beta.shape != (channels,):
            raise ValueError("gamma and beta must have shape (features,)")

        axes = (0,) + tuple(range(2, self.rank))
        broadcast = (1, channels) + (1,) * (self.rank - 2)
        training = True if attrs is None else attrs.get("training", True)
        if training:
            mean = x.mean(axis=axes)
            var = x.var(axis=axes)
            self.running_mean[...] = (
                (1.0 - self.momentum) * self.running_mean + self.momentum * mean
            )
            self.running_var[...] = (
                (1.0 - self.momentum) * self.running_var + self.momentum * var
            )
        else:
            mean = self.running_mean
            var = self.running_var

        mean_b = mean.reshape(broadcast)
        inv_std = 1.0 / np.sqrt(var.reshape(broadcast) + self.eps)
        x_hat = (x - mean_b) * inv_std
        y = x_hat * gamma.reshape(broadcast) + beta.reshape(broadcast)

        cache = {
            "x_shape": x.shape,
            "x_hat": x_hat,
            "gamma": gamma,
            "inv_std": inv_std,
            "axes": axes,
            "broadcast": broadcast,
            "count": x.size // channels,
            "training": training,
        }
        return (y,), cache

    def backward(self, cache, output_grads):
        """BatchNorm1d 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx, dgamma, dbeta)：dx 与 x 同形状，参数梯度沿归一化轴汇总；
        训练与推理分别使用对应语义；不得原地修改传入的梯度数组。
        """
        # TODO(G11)
        (dy,) = output_grads
        dy = np.asarray(dy)
        x_hat = cache["x_hat"]
        inv_std = cache["inv_std"]
        axes = cache["axes"]
        broadcast = cache["broadcast"]
        gamma = cache["gamma"].reshape(broadcast)

        dbeta = dy.sum(axis=axes)
        dgamma = (dy * x_hat).sum(axis=axes)
        if cache["training"]:
            count = cache["count"]
            sum_dy = dy.sum(axis=axes, keepdims=True)
            sum_dy_xhat = (dy * x_hat).sum(axis=axes, keepdims=True)
            dx = (gamma * inv_std / count) * (
                count * dy - sum_dy - x_hat * sum_dy_xhat
            )
        else:
            dx = dy * gamma * inv_std
        return dx, dgamma, dbeta
