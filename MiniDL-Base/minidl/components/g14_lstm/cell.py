"""G14 LSTM 单步计算、双输出局部反向和计算图入口。"""

import numpy as np


def _sigmoid(x):
    """计算 LSTM 门所需的数值稳定 sigmoid。

    参数 x：NumPy 数组。返回同形状数组；极大正/负输入下结果有限且正确
    （按正负分支分别计算）。
    返回形式：return sig   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G14)
    x = np.asarray(x)
    sig = np.empty(x.shape, dtype=np.result_type(x.dtype, np.float64))
    positive = x >= 0
    sig[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    negative = np.exp(x[~positive])
    sig[~positive] = negative / (1.0 + negative)
    return sig


class LSTMCell:
    """Inputs (x, h, c, W_x, W_h, b), outputs (h_next, c_next)."""

    def forward(self, inputs, *, attrs):
        """计算 LSTM 单步前向，门拼接顺序固定 i、f、g、o。

        参数 inputs=(x, h, c, Wx, Wh, b)：形状 (B,D)/(B,H)/(B,H)/(D,4H)/(H,4H)/(4H,)；
        attrs 恒为 {}。g 门用 tanh，i/f/o 门用 sigmoid；输入与门参数尺寸不一致时抛 ValueError。
        返回 (outputs, cache)：outputs=(h_next, c_next) 两个输出，顺序不能互换；
        cache 记录各门激活等反向信息，不得原地修改输入。
        返回形式：return ((h_next, c_next), cache)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G14)
        x, h, c, w_x, w_h, b = inputs
        if x.ndim != 2 or h.ndim != 2 or c.ndim != 2:
            raise ValueError("x, h and c must be 2-D arrays")
        if c.shape != h.shape or x.shape[0] != h.shape[0]:
            raise ValueError("x, h and c have inconsistent batch or hidden sizes")
        hidden = h.shape[1]
        if (
            w_x.shape != (x.shape[1], 4 * hidden)
            or w_h.shape != (hidden, 4 * hidden)
            or b.shape != (4 * hidden,)
        ):
            raise ValueError("gate parameter shapes do not match the input sizes")

        gates = x @ w_x + h @ w_h + b
        i = _sigmoid(gates[:, :hidden])
        f = _sigmoid(gates[:, hidden : 2 * hidden])
        g = np.tanh(gates[:, 2 * hidden : 3 * hidden])
        o = _sigmoid(gates[:, 3 * hidden :])
        c_next = f * c + i * g
        tanh_c = np.tanh(c_next)
        h_next = o * tanh_c
        cache = (x, h, c, w_x, w_h, i, f, g, o, tanh_c)
        return (h_next, c_next), cache

    def backward(self, cache, output_grads):
        """LSTMCell 的向量—雅可比积（双输出梯度）。

        参数 cache：forward 返回的缓存；output_grads=(dh_next, dc_next) 与两个输出一一对应。
        返回 (dx, dh, dc, dWx, dWh, db)：与六个输入对应；不能漏掉经 h_next 传到
        细胞状态的贡献；不得原地修改传入的梯度数组。
        返回形式：return (dx, dh, dc, dWx, dWh, db)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G14)
        x, h, c, w_x, w_h, i, f, g, o, tanh_c = cache
        dh_next, dc_next = output_grads
        dh_next = np.asarray(dh_next)
        dc_total = np.asarray(dc_next) + dh_next * o * (1.0 - tanh_c**2)

        do = dh_next * tanh_c
        di = dc_total * g
        dg = dc_total * i
        df = dc_total * c

        d_gates = np.concatenate(
            [
                di * i * (1.0 - i),
                df * f * (1.0 - f),
                dg * (1.0 - g * g),
                do * o * (1.0 - o),
            ],
            axis=1,
        )
        dx = d_gates @ w_x.T
        dh = d_gates @ w_h.T
        dc = dc_total * f
        dwx = x.T @ d_gates
        dwh = h.T @ d_gates
        db = d_gates.sum(axis=0)
        return dx, dh, dc, dwx, dwh, db


def lstm_step(x, state, parameters, *, apply_fn=None):
    """执行一步 LSTM 并保留图连接。

    参数 x：本步输入；state=(h, c) 双状态；parameters=(Wx, Wh, b)；
    keyword-only apply_fn：缺省时使用公共 apply，保持图连接。
    返回 (h_next, c_next)：两个图输出（不返回时间循环的 (y,state) 包装；
    接入扫描时整理为 (h_next, (h_next, c_next))）。
    返回形式：return (h_next, c_next)   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G14)
    h, c = state
    w_x, w_h, b = parameters
    if apply_fn is None:
        from ...runtime import apply as apply_fn
    h_next, c_next = apply_fn(LSTMCell(), x, h, c, w_x, w_h, b)
    return h_next, c_next
