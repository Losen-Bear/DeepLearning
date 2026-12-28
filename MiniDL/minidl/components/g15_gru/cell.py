"""G15 reset-after GRU 单元，双偏置分离。"""

import numpy as np
from ..g06_losses.activations import sigmoid


class GRUCell:
    def forward(self, inputs, *, attrs):
        """按 reset-after 约定计算 GRU 单步前向，门顺序 r、z、n。

        参数 inputs=(x, h, Wx, Wh, bx, bh)：形状 (B,D)/(B,H)/(D,3H)/(H,3H)/(3H,)/(3H,)，
        两路投影分别保留偏置；attrs 恒为 {}。候选状态的循环投影含 bh 的 n 段后再乘
        reset gate，最终状态为 (1-z)*n + z*h；参数/状态尺寸不匹配时抛 ValueError。
        返回 (outputs, cache)：outputs=(h_next,)，形状 (B,H)；
        cache 记录各门激活等反向信息，不得原地修改输入。
        返回形式：return ((h_next,), cache)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G15)
        x, h, w_x, w_h, b_x, b_h = inputs
        if x.ndim != 2 or h.ndim != 2:
            raise ValueError("x and h must be 2-D arrays")
        hidden = h.shape[1]
        if x.shape[0] != h.shape[0]:
            raise ValueError("x and h have inconsistent batch sizes")
        if (
            w_x.shape != (x.shape[1], 3 * hidden)
            or w_h.shape != (hidden, 3 * hidden)
            or b_x.shape != (3 * hidden,)
            or b_h.shape != (3 * hidden,)
        ):
            raise ValueError("GRU parameter shapes do not match the input sizes")

        input_part = x @ w_x + b_x
        hidden_part = h @ w_h + b_h
        r = sigmoid(input_part[:, :hidden] + hidden_part[:, :hidden])
        z = sigmoid(input_part[:, hidden : 2 * hidden] + hidden_part[:, hidden : 2 * hidden])
        recurrent_candidate = hidden_part[:, 2 * hidden :]
        n = np.tanh(input_part[:, 2 * hidden :] + r * recurrent_candidate)
        h_next = (1.0 - z) * n + z * h
        cache = (x, h, w_x, w_h, r, z, n, recurrent_candidate)
        return (h_next,), cache

    def backward(self, cache, output_grads):
        """GRUCell 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dh_next,) 与输出一一对应。
        返回 (dx, dh, dWx, dWh, dbx, dbh)：与六个输入对应，
        输入偏置与循环偏置分别求导；不得原地修改传入的梯度数组。
        返回形式：return (dx, dh, dWx, dWh, dbx, dbh)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G15)
        x, h, w_x, w_h, r, z, n, recurrent_candidate = cache
        (dh_next,) = output_grads
        dh_next = np.asarray(dh_next)

        d_n = dh_next * (1.0 - z)
        d_z = dh_next * (h - n)
        dh_direct = dh_next * z

        d_candidate_pre = d_n * (1.0 - n * n)
        d_recurrent_candidate = d_candidate_pre * r
        d_r = d_candidate_pre * recurrent_candidate

        d_r_pre = d_r * r * (1.0 - r)
        d_z_pre = d_z * z * (1.0 - z)

        d_input = np.concatenate([d_r_pre, d_z_pre, d_candidate_pre], axis=1)
        d_hidden = np.concatenate(
            [d_r_pre, d_z_pre, d_recurrent_candidate], axis=1
        )

        dx = d_input @ w_x.T
        dh = d_hidden @ w_h.T + dh_direct
        dwx = x.T @ d_input
        dwh = h.T @ d_hidden
        dbx = d_input.sum(axis=0)
        dbh = d_hidden.sum(axis=0)
        return dx, dh, dwx, dwh, dbx, dbh


def gru_step_adapter(apply_fn, parameters):
    """把统一 apply 接口包装成可交给扫描循环的 GRU step。

    参数 apply_fn：保留图连接的 apply 封装；parameters：参数序列，顺序为 Wx/Wh/bx/bh。
    返回 step(x, h)：调用 apply_fn 连接 GRUCell，结果为 (h_next, h_next)
    （本步输出与下一状态相同）；不返回 cache，不套局部算子协议。
    返回形式：return step   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G15)
    w_x, w_h, b_x, b_h = parameters

    def step(x, h):
        (h_next,) = apply_fn(GRUCell(), x, h, w_x, w_h, b_x, b_h)
        return h_next, h_next

    return step


def compare_parameter_counts(config):
    """按本实验偏置约定计算三类循环网络的参数量。

    参数 config：含 input_dim=D、hidden_dim=H 的配置。
    返回仅含 rnn/lstm/gru 整数值的字典：RNN 一份偏置、LSTM 四门一份拼接偏置、
    GRU 三门两路偏置；不返回 cache。
    返回形式：return {'rnn': rnn_count, 'lstm': lstm_count, 'gru': gru_count}   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G15)
    features = int(config["input_dim"])
    hidden = int(config["hidden_dim"])
    weights = (features + hidden) * hidden
    rnn_count = weights + hidden
    lstm_count = 4 * (weights + hidden)
    gru_count = 3 * (weights + 2 * hidden)
    return {"rnn": rnn_count, "lstm": lstm_count, "gru": gru_count}
