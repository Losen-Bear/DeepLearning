"""G16 末维归一化及可学习缩放与偏移。"""

import numpy as np


class LayerNorm:
    def forward(self, inputs, *, attrs):
        """沿最后一维做 LayerNorm 归一化。

        参数 inputs=(x, gamma, beta)：gamma/beta 均为 (D,)，D 为 x 最后一维；
        attrs：eps 默认 1e-5 且必须为正。形状或 eps 不符时抛 ValueError。
        沿最后一维用总体方差归一化，各批次和时间位置互不混合；
        输出 y=(x-mean)/sqrt(var+eps)*gamma+beta（eps 加在方差上再开方）。
        返回 (outputs, cache)：outputs=(y,) 与 x 同形状；cache 记录均值、方差等，
        不维护 BatchNorm 式运行统计，也不随训练/推理模式改变；不得原地修改输入。
        """
        # TODO(G16)
        x, gamma, beta = inputs
        x = np.asarray(x)
        gamma = np.asarray(gamma)
        beta = np.asarray(beta)
        if x.ndim < 1:
            raise ValueError("LayerNorm expects at least one dimension")
        width = x.shape[-1]
        if gamma.shape != (width,) or beta.shape != (width,):
            raise ValueError("gamma and beta must both have shape (D,)")
        eps = attrs.get("eps", 1e-5) if attrs else 1e-5
        try:
            eps = float(eps)
        except (TypeError, ValueError):
            raise ValueError("eps must be a positive number")
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be a positive number")
        mean = np.mean(x, axis=-1, keepdims=True)
        centered = x - mean
        variance = np.mean(centered * centered, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(variance + eps)
        normalized = centered * inv_std
        y = normalized * gamma + beta
        return (y,), (normalized, inv_std, gamma)

    def backward(self, cache, output_grads):
        """LayerNorm 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx, dgamma, dbeta)：dx 与 x 同形状；gamma/beta 只覆盖最后一维，
        参数梯度汇总所有前缀维；不得原地修改传入的梯度数组。
        """
        # TODO(G16)
        normalized, inv_std, gamma = cache
        (dy,) = output_grads
        dy = np.asarray(dy)
        dnormalized = dy * gamma
        axes = tuple(range(dnormalized.ndim - 1))
        mean_dnormalized = np.mean(dnormalized, axis=-1, keepdims=True)
        mean_dnormalized_normalized = np.mean(
            dnormalized * normalized, axis=-1, keepdims=True
        )
        dx = inv_std * (
            dnormalized - mean_dnormalized - normalized * mean_dnormalized_normalized
        )
        dgamma = np.sum(dy * normalized, axis=axes)
        dbeta = np.sum(dy, axis=axes)
        return (dx, dgamma, dbeta)
