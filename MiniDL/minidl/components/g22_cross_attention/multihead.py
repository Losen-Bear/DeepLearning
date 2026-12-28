"""G22 投影多头交叉注意力与参数梯度。"""
import numpy as np
from .cross_attention import ScaledCrossAttention, _blocked_mask


def _matrix(value, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError(f"{name} must be a nonempty matrix")
    return array


class MultiHeadCrossAttentionOp:
    def __init__(self, num_heads=2):
        """构造多头交叉注意力算子并校验头数。

        参数 num_heads：正整数头数 H，默认 2；0、负数、浮点数和布尔值
        （包括 True）都不接受，非法时抛 ValueError。保存头数供拆头/合头
        使用；不要求投影偏置。
        """
        # TODO(G22)
        if isinstance(num_heads, (bool, np.bool_)) or not isinstance(num_heads, (int, np.integer)):
            raise ValueError("num_heads must be a positive integer")
        if int(num_heads) <= 0:
            raise ValueError("num_heads must be a positive integer")
        self.num_heads = int(num_heads)

    def forward(self, inputs, *, attrs):
        """计算带投影的多头交叉注意力前向。

        参数 inputs=(query, context, Wq, Wk, Wv, Wo, blocked)：query (B,Tq,Dq)、
        context (B,Ts,Ds)；Wq (Dq,Dm)、Wk/Wv (Ds,Dm)、Wo (Dm,Do)，Dm 能被 H 整除；
        blocked 为 None 或可广播到 (B,H,Tq,Ts) 的掩码（头间共享）；attrs 恒为 {}。
        每头宽度 Dm/H，拆拼不能混合 batch、头或查询位置；类型/形状不符时抛 ValueError。
        返回 (outputs, cache)：outputs=(y,)，形状 (B,Tq,Do)；
        cache['weights'] 为 (B,H,Tq,Ts)；每次调用缓存独立，不得原地修改输入。
        返回形式：return ((y,), cache)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G22)
        if len(inputs) != 7:
            raise ValueError("Expected (query, context, Wq, Wk, Wv, Wo, blocked)")
        query = np.asarray(inputs[0], dtype=np.float64)
        context = np.asarray(inputs[1], dtype=np.float64)
        if query.ndim != 3 or context.ndim != 3:
            raise ValueError("query and context must be three-dimensional")
        if min(query.shape) < 1 or min(context.shape) < 1:
            raise ValueError("query and context must have positive dimensions")
        wq = _matrix(inputs[2], "Wq")
        wk = _matrix(inputs[3], "Wk")
        wv = _matrix(inputs[4], "Wv")
        wo = _matrix(inputs[5], "Wo")
        batch, query_length, query_width = query.shape
        context_batch, source_length, context_width = context.shape
        if context_batch != batch:
            raise ValueError("query and context batch sizes differ")
        heads = self.num_heads
        if wq.shape[0] != query_width:
            raise ValueError("Wq input width must match query width")
        if wk.shape[0] != context_width or wv.shape[0] != context_width:
            raise ValueError("Wk/Wv input width must match context width")
        model_width = wq.shape[1]
        if wk.shape[1] != model_width or wv.shape[1] != model_width:
            raise ValueError("Wq/Wk/Wv model widths differ")
        if wo.shape[0] != model_width:
            raise ValueError("Wo input width must match the model width")
        if model_width % heads:
            raise ValueError("Model width must be divisible by the number of heads")
        mask_input = inputs[6]
        if mask_input is not None:
            mask_array = np.asarray(mask_input)
            if mask_array.ndim == 3:
                if mask_array.shape[0] != batch:
                    raise ValueError("blocked batch size does not match query")
                mask_input = mask_array[:, None]
        blocked = _blocked_mask(mask_input, (batch, heads, query_length, source_length))
        head_width = model_width // heads
        projected_q = np.matmul(query, wq)
        projected_k = np.matmul(context, wk)
        projected_v = np.matmul(context, wv)
        heads_q = projected_q.reshape(batch, query_length, heads, head_width)
        heads_k = projected_k.reshape(batch, source_length, heads, head_width)
        heads_v = projected_v.reshape(batch, source_length, heads, head_width)
        heads_q = heads_q.transpose(0, 2, 1, 3).reshape(batch * heads, query_length, head_width)
        heads_k = heads_k.transpose(0, 2, 1, 3).reshape(batch * heads, source_length, head_width)
        heads_v = heads_v.transpose(0, 2, 1, 3).reshape(batch * heads, source_length, head_width)
        shared_blocked = None
        if blocked is not None:
            shared_blocked = np.broadcast_to(
                blocked, (batch, heads, query_length, source_length)
            ).reshape(batch * heads, query_length, source_length)
        attention = ScaledCrossAttention()
        (head_output,), head_cache = attention.forward(
            (heads_q, heads_k, heads_v, shared_blocked), attrs={}
        )
        merged = head_output.reshape(batch, heads, query_length, head_width)
        merged = merged.transpose(0, 2, 1, 3).reshape(batch, query_length, model_width)
        y = np.matmul(merged, wo)
        cache = {
            "query": query,
            "context": context,
            "wq": wq,
            "wk": wk,
            "wv": wv,
            "wo": wo,
            "merged": merged,
            "head_cache": head_cache,
            "weights": head_cache["weights"].reshape(
                batch, heads, query_length, source_length
            ),
            "output_shape": y.shape,
            "batch": batch,
            "heads": heads,
            "query_length": query_length,
            "source_length": source_length,
            "head_width": head_width,
        }
        return (y,), cache

    def backward(self, cache, output_grads):
        """MultiHeadCrossAttentionOp 的向量—雅可比积（六路梯度）。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应，
        种子形状不符时抛 ValueError。
        返回 (dquery, dcontext, dWq, dWk, dWv, dWo, None)：与六个浮点输入同形状；
        context 同时用于 K 和 V，两路贡献必须相加到同一 dcontext；
        全屏蔽行对该行 Wo 的贡献为零；blocked 不求导，末项固定 None；
        不得原地修改传入的梯度数组。
        返回形式：return (dquery, dcontext, dWq, dWk, dWv, dWo, None)   # 元素名称仅供参考，个数与顺序必须一致
        """
        # TODO(G22)
        dy = np.asarray(output_grads[0], dtype=np.float64)
        if dy.shape != cache["output_shape"]:
            raise ValueError("MultiHeadCrossAttentionOp gradient shape does not match its output")
        batch = cache["batch"]
        heads = cache["heads"]
        head_width = cache["head_width"]
        query_length = cache["query_length"]
        source_length = cache["source_length"]
        merged = cache["merged"]
        dwo = np.einsum("bqm,bqo->mo", merged, dy)
        dmerged = np.matmul(dy, cache["wo"].transpose(1, 0))
        dmerged = dmerged.reshape(batch, query_length, heads, head_width)
        dmerged = dmerged.transpose(0, 2, 1, 3).reshape(
            batch * heads, query_length, head_width
        )
        dhq, dhk, dhv, _ = ScaledCrossAttention().backward(cache["head_cache"], (dmerged,))
        dq = dhq.reshape(batch, heads, query_length, head_width)
        dq = dq.transpose(0, 2, 1, 3).reshape(batch, query_length, -1)
        dk = dhk.reshape(batch, heads, source_length, head_width)
        dk = dk.transpose(0, 2, 1, 3).reshape(batch, source_length, -1)
        dv = dhv.reshape(batch, heads, source_length, head_width)
        dv = dv.transpose(0, 2, 1, 3).reshape(batch, source_length, -1)
        dquery = np.matmul(dq, cache["wq"].transpose(1, 0))
        dcontext = np.matmul(dk, cache["wk"].transpose(1, 0)) + np.matmul(
            dv, cache["wv"].transpose(1, 0)
        )
        dwq = np.einsum("bqd,bqm->dm", cache["query"], dq)
        dwk = np.einsum("bsd,bsm->dm", cache["context"], dk)
        dwv = np.einsum("bsd,bsm->dm", cache["context"], dv)
        return dquery, dcontext, dwq, dwk, dwv, dwo, None
