"""G13 可微掩码扫描：保留终态并零填充输出。"""

import numpy as np


def _ndim(value):
    """读取数组或张量的维数而不转换成 NumPy。"""
    return getattr(value, "ndim", len(np.shape(value)))


def _sample_mask(mask, ndim):
    """把 (B,) 的有效性掩码整形到可与其他数组逐样本广播。"""
    return np.reshape(mask, (mask.shape[0],) + (1,) * max(ndim - 1, 0))


def masked_scan(step, xs, state, lengths, *, api):
    """按样本长度屏蔽的变长时间循环。

    参数 step：step(x_t, state) 返回 (y_t, next_state)；xs：(B,T,D) 序列；
    state：初始状态（兼容普通状态和元组状态）；lengths：(B,)，每项在 [0,T]；
    keyword-only api：提供 slice_time、stack、where（可求导选择，元组状态逐项选择）。
    无效时间位置输出为零、状态保持不变（不能只屏蔽输出而继续更新状态）；
    长度为零的样本最终状态等于初始状态。返回 (整段输出, 最终状态)。
    返回形式：return (outputs, final_state)   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G13)
    if len(xs.shape) != 3:
        raise ValueError("xs must have shape (B, T, D)")
    steps = xs.shape[1]
    batch = xs.shape[0]
    lengths = np.asarray(lengths).reshape(-1)
    if lengths.shape[0] != batch:
        raise ValueError("lengths must contain one entry per sequence")
    if np.any(lengths < 0) or np.any(lengths > steps):
        raise ValueError("lengths must lie in [0, T]")

    def select(active, new, old):
        return api.where(_sample_mask(active, _ndim(old)), new, old)

    collected = []
    for time in range(steps):
        active = time < lengths
        y_t, next_state = step(api.slice_time(xs, time), state)
        zeroed = api.where(_sample_mask(active, _ndim(y_t)), y_t, 0.0)
        if isinstance(next_state, tuple):
            state = tuple(
                select(active, new, old) for new, old in zip(next_state, state)
            )
        else:
            state = select(active, next_state, state)
        collected.append(zeroed)
    return api.stack(collected, axis=1), state
