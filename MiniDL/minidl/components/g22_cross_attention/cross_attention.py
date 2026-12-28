"""G22 独立交叉注意力，True 表示源位被遮挡。"""
import numpy as np


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _blocked_mask(blocked, shape, name="blocked"):
    """把 None 或布尔数组校验并广播成指定的屏蔽形状。"""
    if blocked is None:
        return None
    mask = np.asarray(blocked)
    if mask.dtype != np.bool_:
        raise ValueError(f"{name} must be a boolean array")
    try:
        return np.broadcast_to(mask, shape)
    except ValueError as error:
        raise ValueError(f"{name} has an incompatible shape") from error


def combine_cross_masks(batch, query_length, source_length, key_padding_mask=None, attention_mask=None):
    """组合 padding 与 attention 掩码为跨头共享的三维布尔屏蔽。

    参数 batch：批大小 B；query_length：Tq；source_length：Ts；
    key_padding_mask：bool (B,Ts) 或 None；attention_mask：bool (Tq,Ts) 或 (B,Tq,Ts) 或 None。
    类型/形状不符时抛 ValueError。按逻辑或返回新的 bool (B,Tq,Ts)，
    True 表示禁止关注；不修改输入数组，直接返回掩码、不返回 cache。
    返回形式：return blocked   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G22)
    batch = _positive_int(batch, "batch")
    query_length = _positive_int(query_length, "query_length")
    source_length = _positive_int(source_length, "source_length")
    blocked = np.zeros((batch, query_length, source_length), dtype=bool)
    if key_padding_mask is not None:
        padding = np.asarray(key_padding_mask)
        if padding.dtype != np.bool_ or padding.shape != (batch, source_length):
            raise ValueError("key_padding_mask must be a bool array of shape (B, Ts)")
        blocked |= padding[:, None, :]
    if attention_mask is not None:
        attention = np.asarray(attention_mask)
        if attention.dtype != np.bool_ or attention.shape not in (
            (query_length, source_length),
            (batch, query_length, source_length),
        ):
            raise ValueError("attention_mask must be bool (Tq, Ts) or (B, Tq, Ts)")
        blocked |= attention if attention.ndim == 3 else attention[None, :, :]
    return blocked


class ScaledCrossAttention:
    def forward(self, inputs, *, attrs):
        """计算单头缩放点积交叉注意力前向。

        参数 inputs=(Q, K, V, blocked)：Q (B,Tq,Dk)、K (B,Ts,Dk)、V (B,Ts,Dv)，
        各维为正，Tq/Ts 可不同；blocked 为 None 或 bool (B,Tq,Ts)（True 禁止关注）；
        attrs 恒为 {}。打分按 sqrt(Dk) 缩放，softmax 数值稳定，
        全屏蔽行的权重、输出和梯度贡献均为零（不强行填均匀权重）。
        返回 (outputs, cache)：outputs=(y,)，形状 (B,Tq,Dv)；
        cache['weights'] 为 (B,Tq,Ts) 注意力权重；类型/形状不符时抛 ValueError。
        返回形式：return ((y,), cache)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G22)
        if len(inputs) != 4:
            raise ValueError("ScaledCrossAttention expects (Q, K, V, blocked)")
        q = np.asarray(inputs[0], dtype=np.float64)
        k = np.asarray(inputs[1], dtype=np.float64)
        v = np.asarray(inputs[2], dtype=np.float64)
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("Q, K and V must be three-dimensional")
        if min(q.shape) < 1 or min(k.shape) < 1 or min(v.shape) < 1:
            raise ValueError("Q, K and V must have positive dimensions")
        batch, query_length, key_width = q.shape
        key_batch, source_length, key_width_k = k.shape
        value_batch, value_length, value_width = v.shape
        if (
            key_batch != batch
            or value_batch != batch
            or key_width_k != key_width
            or value_length != source_length
        ):
            raise ValueError("Q, K and V shapes are incompatible")
        blocked = _blocked_mask(inputs[3], (batch, query_length, source_length))
        scale = 1.0 / np.sqrt(key_width)
        scores = np.matmul(q, k.transpose(0, 2, 1)) * scale
        if blocked is not None:
            scores = np.where(blocked, -np.inf, scores)
        row_max = np.max(scores, axis=-1, keepdims=True)
        row_max = np.where(np.isfinite(row_max), row_max, 0.0)
        weights = np.exp(scores - row_max)
        if blocked is not None:
            weights = np.where(blocked, 0.0, weights)
        total = np.sum(weights, axis=-1, keepdims=True)
        weights = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
        y = np.matmul(weights, v)
        cache = {
            "q": q,
            "k": k,
            "v": v,
            "weights": weights,
            "scale": scale,
            "blocked": blocked,
            "output_shape": y.shape,
        }
        return (y,), cache

    def backward(self, cache, output_grads):
        """ScaledCrossAttention 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应，
        种子形状不符时抛 ValueError。
        返回 (dQ, dK, dV, None)：与三个浮点输入同形状；
        blocked 不求导，第四项固定 None；不得原地修改传入的梯度数组。
        返回形式：return (dQ, dK, dV, None)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G22)
        dy = np.asarray(output_grads[0], dtype=np.float64)
        if dy.shape != cache["output_shape"]:
            raise ValueError("ScaledCrossAttention gradient shape does not match its output")
        weights = cache["weights"]
        v = cache["v"]
        k = cache["k"]
        q = cache["q"]
        scale = cache["scale"]
        dv = np.matmul(weights.transpose(0, 2, 1), dy)
        dweights = np.matmul(dy, v.transpose(0, 2, 1))
        dscores = weights * (
            dweights - np.sum(dweights * weights, axis=-1, keepdims=True)
        )
        if cache["blocked"] is not None:
            dscores = np.where(cache["blocked"], 0.0, dscores)
        dq = np.matmul(dscores, k) * scale
        dk = np.matmul(dscores.transpose(0, 2, 1), q) * scale
        return dq, dk, dv, None
