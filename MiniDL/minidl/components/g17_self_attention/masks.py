"""G17 组合填充与因果掩码，不修改输入。"""

import numpy as np


def combine_masks(padding_blocked, query_length, *, causal=False):
    """组合 padding 掩码与可选 causal 屏蔽。

    参数 padding_blocked：bool (B,Tk) 的 padding 掩码，类型/形状不合法抛 ValueError；
    query_length：查询长度 Tq；keyword-only causal 默认 False，
    为 True 时要求 Tq=Tk 并额外禁止未来位置，否则支持不同长度。
    返回 bool (B,1,Tq,Tk)：组合时取逻辑或；不修改输入数组。
    """
    # TODO(G17)
    padding = np.asarray(padding_blocked)
    if padding.dtype != np.bool_ or padding.ndim != 2:
        raise ValueError("padding_blocked must be a boolean (B,Tk) array")
    if isinstance(query_length, bool) or not isinstance(
        query_length, (int, np.integer)
    ):
        raise ValueError("query_length must be a non-negative integer")
    if query_length < 0:
        raise ValueError("query_length must be a non-negative integer")
    queries = int(query_length)
    keys = padding.shape[1]
    if causal and queries != keys:
        raise ValueError("causal masking requires equal query and key lengths")
    mask = np.broadcast_to(
        padding[:, None, None, :], (padding.shape[0], 1, queries, keys)
    ).copy()
    if causal:
        mask |= np.triu(np.ones((queries, keys), dtype=bool), k=1)
    return mask
