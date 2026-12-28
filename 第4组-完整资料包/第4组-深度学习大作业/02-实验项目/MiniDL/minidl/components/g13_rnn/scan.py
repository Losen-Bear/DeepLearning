"""G13 可组合时间循环，注入切片保持图连接。"""

from .cell import RNNCell


def scan(step, xs, state, *, slice_time, stack):
    """调用 step 遍历时间维，返回堆叠输出与最终状态。

    参数 step：可调用对象，step(x_t, state) 返回 (y_t, next_state)；
    xs：(B,T,D) 序列且 T>=1，不合法形状/长度抛 ValueError；
    state：调用方提供的初始状态（普通状态或元组状态），循环不得重新清零；
    keyword-only：slice_time(xs,t) 产生 (B,D)，stack(outputs, axis=1) 产生 (B,T,H)，
    通过注入接口保留 Tensor 图连接，不得用 NumPy 转换切断图。
    返回 (整段输出, 最终状态)：整段输出沿 axis=1 堆叠，不返回局部 cache。
    返回形式：return (outputs, final_state)   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G13)
    if len(xs.shape) != 3:
        raise ValueError("xs must have shape (B, T, D)")
    steps = xs.shape[1]
    if steps < 1:
        raise ValueError("xs must contain at least one time step")

    collected = []
    for time in range(steps):
        y_t, state = step(slice_time(xs, time), state)
        collected.append(y_t)
    return stack(collected, axis=1), state


def rnn_step_adapter(apply_fn, parameters):
    """把统一 apply 接口包装成可交给 scan 的 RNN step。

    参数 apply_fn：保留图连接的 apply 封装；parameters：参数序列，顺序为 Wx/Wh/b，
    适配器始终重复使用同一份参数对象。
    返回 step(x_t, state)：调用 apply_fn 连接 RNNCell，同一隐状态同时作为
    本步输出和下一步状态。
    返回形式：return step   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G13)
    wx, wh, b = parameters

    def step(x_t, state):
        (h_next,) = apply_fn(RNNCell(), x_t, state, wx, wh, b)
        return h_next, h_next

    return step
