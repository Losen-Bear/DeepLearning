"""G02 支持广播的逐元素算术及局部导数。"""

import numpy as np


def sum_to_shape(grad, shape):
    """将广播后的梯度按目标形状汇总还原。

    参数 grad：广播后形状的 NumPy 数组；shape：目标形状（可为标量形状 ()）。
    返回与 shape 精确一致的 NumPy 数组：对广播新增的前缀维和原长度为 1 的轴求和。
    """
    # TODO(G02)
    shape = tuple(shape)
    result = np.asarray(grad)
    while result.ndim > len(shape):
        result = result.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and result.shape[axis] != 1:
            result = result.sum(axis=axis, keepdims=True)
    return np.array(result.reshape(shape), copy=True)


class BinaryOp:
    def __init__(self, kind):
        """构造二元四则算子并校验运算类型。

        参数 kind：字符串，仅接受 add/sub/mul/div，其他取值抛 ValueError。
        保存该配置供 forward/backward 使用。
        """
        # TODO(G02)
        if kind not in ("add", "sub", "mul", "div"):
            raise ValueError(
                f"BinaryOp kind must be one of 'add', 'sub', 'mul', 'div', got {kind!r}"
            )
        self.kind = kind

    def forward(self, inputs, *, attrs):
        """计算广播四则运算的前向输出。

        参数 inputs=(a,b)：两个 NumPy 浮点数组；attrs 恒为 {}。
        返回 (outputs, cache)：outputs=(y,)，y 为 NumPy 广播后的结果；
        cache 为反向所需信息（如 a、b 原数组），自行组织，不得原地修改输入。
        """
        # TODO(G02)
        a, b = inputs
        a = np.asarray(a)
        b = np.asarray(b)
        if self.kind == "add":
            y = a + b
        elif self.kind == "sub":
            y = a - b
        elif self.kind == "mul":
            y = a * b
        else:
            y = a / b
        return (y,), (a, b, a.shape, b.shape)

    def backward(self, cache, output_grads):
        """计算二元四则运算的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与 outputs 一一对应。
        返回 (da, db)：与 inputs 等长，每项形状分别等于原 a、b，
        广播后的梯度需经 sum_to_shape 还原；不得原地修改传入的梯度数组。
        """
        # TODO(G02)
        a, b, a_shape, b_shape = cache
        (dy,) = output_grads
        dy = np.asarray(dy)
        if self.kind == "add":
            da = dy
            db = dy
        elif self.kind == "sub":
            da = dy
            db = -dy
        elif self.kind == "mul":
            da = dy * b
            db = dy * a
        else:
            da = dy / b
            db = -dy * a / (b * b)
        return (sum_to_shape(da, a_shape), sum_to_shape(db, b_shape))
