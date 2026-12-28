"""G16 固定前缀批量乘与因果掩码。"""

import numpy as np
from .broadcast_matmul import BroadcastMatmul


class BatchedMatmul(BroadcastMatmul):
    def forward(self, inputs, *, attrs):
        """严格批前缀一致的批矩阵乘（不允许广播）。

        参数 inputs=(A, B)：仅接收三维或四维、维数相同且批前缀完全一致的数组，
        约束不符时抛 ValueError（不能因通用 matmul 允许广播而放宽）；attrs 恒为 {}。
        返回 (outputs, cache)：outputs=(Y,)；cache 与通用批乘反向语义一致。
        """
        # TODO(G16)
        a, b = inputs
        a = np.asarray(a)
        b = np.asarray(b)
        if a.ndim not in (3, 4) or b.ndim not in (3, 4):
            raise ValueError("BatchedMatmul accepts only 3D or 4D inputs")
        if a.ndim != b.ndim:
            raise ValueError("BatchedMatmul inputs must have the same rank")
        if a.shape[:-2] != b.shape[:-2]:
            raise ValueError("BatchedMatmul requires identical batch prefixes")
        if a.shape[-1] != b.shape[-2]:
            raise ValueError("BatchedMatmul inner dimensions do not match")
        return super().forward(inputs, attrs=attrs)


def causal_mask(length):
    """生成布尔因果掩码：严格上三角为 True（不能关注未来）。

    参数 length：非负整数，非法长度抛 ValueError；零长度返回 (0,0) 数组。
    返回 bool (T,T) 二维数组，直接返回掩码本身，不返回 cache、无参数梯度。
    """
    # TODO(G16)
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)):
        raise ValueError("length must be a non-negative integer")
    if length < 0:
        raise ValueError("length must be a non-negative integer")
    size = int(length)
    return np.triu(np.ones((size, size), dtype=bool), k=1)
