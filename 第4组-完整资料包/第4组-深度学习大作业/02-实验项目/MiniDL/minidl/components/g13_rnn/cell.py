"""G13 Tanh RNN 单元及显式局部梯度。"""

import numpy as np


class RNNCell:
    def forward(self, inputs, *, attrs):
        """计算 tanh RNN 单元的前向：h_next = tanh(x@Wx + h@Wh + b)。

        参数 inputs=(x, h, Wx, Wh, b)：形状分别 (B,D)/(B,H)/(D,H)/(H,H)/(H,)；attrs 恒为 {}。
        返回 (outputs, cache)：outputs=(h_next,)，形状 (B,H)；
        cache 记录 x、h、权重等反向所需信息，不得原地修改输入。
        返回形式：return ((h_next,), cache)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G13)
        x, h, wx, wh, b = inputs
        projected = x @ wx + h @ wh + b
        h_next = np.tanh(projected)
        cache = (x, h, wx, wh, h_next)
        return (h_next,), cache

    def backward(self, cache, output_grads):
        """RNNCell 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dh_next,) 与输出一一对应。
        返回 (dx, dh, dWx, dWh, db)：与输入形状和顺序一致；
        参数梯度沿 batch 维汇总；不得原地修改传入的梯度数组。
        返回形式：return (dx, dh, dWx, dWh, db)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G13)
        x, h, wx, wh, h_next = cache
        (dh_next,) = output_grads
        dprojected = np.asarray(dh_next) * (1.0 - h_next * h_next)
        dx = dprojected @ wx.T
        dh = dprojected @ wh.T
        dwx = x.T @ dprojected
        dwh = h.T @ dprojected
        db = dprojected.sum(axis=0)
        return dx, dh, dwx, dwh, db
