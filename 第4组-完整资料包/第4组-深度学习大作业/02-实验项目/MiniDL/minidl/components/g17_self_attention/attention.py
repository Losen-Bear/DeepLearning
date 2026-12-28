"""G17 缩放点积注意力：广播掩码与显式 VJP。"""

import numpy as np
from ..g02_arithmetic.arithmetic import sum_to_shape


class ScaledDotProduct:
    def forward(self, inputs, *, attrs):
        """计算缩放点积注意力的前向输出。

        参数 inputs=(Q, K, V, blocked)：最后两轴依次为序列/特征；Q 末维等于 K 末维，
        K/V 序列长度相同、Q 长度可不同，前缀维按矩阵乘规则广播；blocked 为 None 或
        可广播到打分形状的 bool 掩码（True 禁止关注，兼容 (B,1,Tq,Tk)）；
        attrs 恒为 {}。打分按键特征维平方根缩放，各查询行沿键序列 softmax 归一化，
        全屏蔽行的权重和输出为零（不退化为均匀权重），极大打分不产生不必要溢出。
        返回 (outputs, cache)：outputs=(y,)，末两维为 (Tq,Dv)；cache 记录权重等，
        不得原地修改输入。
        """
        # TODO(G17)
        q, k, v, blocked = inputs
        q = np.asarray(q)
        k = np.asarray(k)
        v = np.asarray(v)
        if q.ndim < 2 or k.ndim < 2 or v.ndim < 2:
            raise ValueError("ScaledDotProduct expects inputs with at least two dimensions")
        if q.shape[-1] != k.shape[-1]:
            raise ValueError("Q and K feature dimensions must match")
        if k.shape[-2] != v.shape[-2]:
            raise ValueError("K and V sequence lengths must match")
        depth = q.shape[-1]
        if depth < 1:
            raise ValueError("The key feature dimension must be positive")
        scale = 1.0 / np.sqrt(depth)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
        mask = None
        if blocked is not None:
            mask = np.asarray(blocked).astype(bool)
            while mask.ndim > len(scores.shape) and mask.shape[0] == 1:
                mask = mask[0]
            try:
                mask = np.broadcast_to(mask, scores.shape)
            except ValueError:
                raise ValueError("blocked mask cannot be broadcast to the score shape")
        if mask is None:
            row_max = np.max(scores, axis=-1, keepdims=True)
            exponentials = np.exp(scores - row_max)
            weights = exponentials / np.sum(exponentials, axis=-1, keepdims=True)
        else:
            blocked_scores = np.where(mask, -np.inf, scores)
            row_max = np.max(blocked_scores, axis=-1, keepdims=True)
            row_max = np.where(np.isfinite(row_max), row_max, 0.0)
            exponentials = np.exp(blocked_scores - row_max)
            totals = np.sum(exponentials, axis=-1, keepdims=True)
            weights = np.zeros_like(exponentials)
            np.divide(exponentials, totals, out=weights, where=totals > 0)
        y = np.matmul(weights, v)
        return (y,), (q, k, v, weights, scale, mask, q.shape, k.shape, v.shape)

    def backward(self, cache, output_grads):
        """ScaledDotProduct 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dQ, dK, dV, None)：各梯度还原 Q/K/V 原始输入形状（前缀广播需归约），
        全屏蔽行的贡献为零；掩码不求导，第四项固定 None；不得原地修改传入的梯度数组。
        """
        # TODO(G17)
        q, k, v, weights, scale, mask, q_shape, k_shape, v_shape = cache
        (dy,) = output_grads
        dy = np.asarray(dy)
        dv = np.matmul(np.swapaxes(weights, -1, -2), dy)
        dweights = np.matmul(dy, np.swapaxes(v, -1, -2))
        projection = np.sum(dweights * weights, axis=-1, keepdims=True)
        dscores = weights * (dweights - projection)
        if mask is not None:
            dscores = np.where(mask, 0.0, dscores)
        dq = np.matmul(dscores, k) * scale
        dk = np.matmul(np.swapaxes(dscores, -1, -2), q) * scale
        return (
            sum_to_shape(dq, q_shape),
            sum_to_shape(dk, k_shape),
            sum_to_shape(dv, v_shape),
            None,
        )
