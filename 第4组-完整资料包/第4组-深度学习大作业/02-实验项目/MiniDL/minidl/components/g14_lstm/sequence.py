"""G14 显式 LSTM BPTT，不依赖图级扫描。"""

import numpy as np
from .cell import LSTMCell


class LSTMSequence:
    def forward(self, inputs, *, attrs):
        """整段展开 LSTM 前向（自行保存每步缓存，不依赖外组 scan）。

        参数 inputs=(xs, h0, c0, Wx, Wh, b)：xs 为 (B,T,D) 且 T>=1（长度为零抛 ValueError），
        Wx/Wh/b 形状 (D,4H)/(H,4H)/(4H,)；attrs 恒为 {}。
        返回 (outputs, cache)：outputs=(ys, h_last, c_last)，ys 为 (B,T,H)，
        h_last、c_last 为 (B,H)；cache 保存每步反向所需信息，不得原地修改输入。
        返回形式：return ((ys, h_last, c_last), cache)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G14)
        xs, h0, c0, w_x, w_h, b = inputs
        if xs.ndim != 3:
            raise ValueError("xs must have shape (B, T, D)")
        steps = xs.shape[1]
        if steps < 1:
            raise ValueError("xs must contain at least one time step")

        cell = LSTMCell()
        h, c = h0, c0
        outputs = []
        caches = []
        for time in range(steps):
            (h, c), step_cache = cell.forward(
                (xs[:, time, :], h, c, w_x, w_h, b), attrs={}
            )
            outputs.append(h)
            caches.append(step_cache)
        ys = np.stack(outputs, axis=1)
        cache = (cell, caches, xs.shape, h0.shape)
        return (ys, h, c), cache

    def backward(self, cache, output_grads):
        """整段 LSTM 的显式 BPTT。

        参数 cache：forward 返回的逐步缓存；output_grads=(dys, dh_last, dc_last)，
        与三个输出一一对应，整段输出与最终状态的贡献都要计入（梯度汇合）。
        返回 (dxs, dh0, dc0, dWx, dWh, db)：与六个输入对应；共享权重梯度跨所有
        时间步相加；不得原地修改传入的梯度数组。
        返回形式：return (dxs, dh0, dc0, dWx, dWh, db)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G14)
        cell, caches, xs_shape, state_shape = cache
        dys, dh_last, dc_last = output_grads
        dys = np.asarray(dys)

        dxs = np.zeros(xs_shape, dtype=dys.dtype)
        dwx = np.zeros((xs_shape[2], caches[0][3].shape[1]), dtype=dys.dtype)
        dwh = np.zeros((state_shape[1], caches[0][4].shape[1]), dtype=dys.dtype)
        db = np.zeros(caches[0][4].shape[1], dtype=dys.dtype)

        dh = np.asarray(dh_last)
        dc = np.asarray(dc_last)
        for time in range(len(caches) - 1, -1, -1):
            dx, dh, dc, step_dwx, step_dwh, step_db = cell.backward(
                caches[time], (dys[:, time, :] + dh, dc)
            )
            dxs[:, time, :] = dx
            dwx += step_dwx
            dwh += step_dwh
            db += step_db
        return dxs, dh, dc, dwx, dwh, db
