"""G15 显式 GRU BPTT，输出序列与终态。"""

import numpy as np
from .cell import GRUCell


class GRUSequence:
    def forward(self, inputs, *, attrs):
        """整段展开 GRU 前向。

        参数 inputs=(xs, h0, Wx, Wh, bx, bh)：xs 为 (B,T,D) 且 T>=1，其余形状与
        GRUCell 一致；attrs 恒为 {}。参数在时间上共享，不得每步重建权重。
        返回 (outputs, cache)：outputs=(ys, h_last)，ys 为 (B,T,H)、h_last 为 (B,H)；
        cache 保存每步反向所需信息，不得原地修改输入。
        返回形式：return ((ys, h_last), cache)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G15)
        xs, h0, w_x, w_h, b_x, b_h = inputs
        if xs.ndim != 3:
            raise ValueError("xs must have shape (B, T, D)")
        steps = xs.shape[1]
        if steps < 1:
            raise ValueError("xs must contain at least one time step")

        cell = GRUCell()
        h = h0
        outputs = []
        caches = []
        for time in range(steps):
            (h,), step_cache = cell.forward(
                (xs[:, time, :], h, w_x, w_h, b_x, b_h), attrs={}
            )
            outputs.append(h)
            caches.append(step_cache)
        ys = np.stack(outputs, axis=1)
        cache = (cell, caches, xs.shape, h0.shape)
        return (ys, h), cache

    def backward(self, cache, output_grads):
        """整段 GRU 的显式 BPTT。

        参数 cache：forward 返回的逐步缓存；output_grads=(dys, dh_last) 两种子分别提供，
        即使最后时刻数值一致，反向也要汇合两路贡献。
        返回 (dxs, dh0, dWx, dWh, dbx, dbh)：与六个输入对应，
        共享参数梯度累加所有时间步；不得原地修改传入的梯度数组。
        返回形式：return (dxs, dh0, dWx, dWh, dbx, dbh)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G15)
        cell, caches, xs_shape, state_shape = cache
        dys, dh_last = output_grads
        dys = np.asarray(dys)

        dxs = np.zeros(xs_shape, dtype=dys.dtype)
        dwx = np.zeros((xs_shape[2], caches[0][2].shape[1]), dtype=dys.dtype)
        dwh = np.zeros((state_shape[1], caches[0][3].shape[1]), dtype=dys.dtype)
        dbx = np.zeros(caches[0][3].shape[1], dtype=dys.dtype)
        dbh = np.zeros(caches[0][3].shape[1], dtype=dys.dtype)

        dh = np.asarray(dh_last)
        for time in range(len(caches) - 1, -1, -1):
            dx, dh, step_dwx, step_dwh, step_dbx, step_dbh = cell.backward(
                caches[time], (dys[:, time, :] + dh,)
            )
            dxs[:, time, :] = dx
            dwx += step_dwx
            dwh += step_dwh
            dbx += step_dbx
            dbh += step_dbh
        return dxs, dh, dwx, dwh, dbx, dbh
