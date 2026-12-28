"""G01 张量数据所有权与梯度跟踪控制。"""

import numpy as np
from .tensor import Tensor


def clone_tensor(tensor):
    """返回数据独立、跟踪开关与源张量一致的新叶子张量。

    参数 tensor：源 Tensor。
    返回新 Tensor：data 为独立副本，requires_grad 沿用源值；grad、_node、_slot 均为 None。
    不复制源对象已有梯度；修改副本不得影响原数据。
    """
    # TODO(G01)
    return Tensor(np.array(tensor.data, copy=True), requires_grad=tensor.requires_grad)


def detach_tensor(tensor):
    """返回与源张量共享底层 data、关闭跟踪且无图关联的新张量。

    参数 tensor：源 Tensor。
    返回新 Tensor：requires_grad=False，与源共享 data；grad、_node、_slot 均为 None。
    不得实现为数据副本；不继承源对象的已有梯度或图节点。
    """
    # TODO(G01)
    result = Tensor.__new__(Tensor)
    result.data = tensor.data
    result.requires_grad = False
    result.grad = None
    result._node = None
    result._slot = None
    return result


def astype_tensor(tensor, dtype):
    """创建转换为指定 dtype、数据独立的张量。

    参数 tensor：源 Tensor；dtype：目标 NumPy 数据类型。
    返回新 Tensor：data 为类型转换后的独立副本。
    目标仍为浮点类型时保留源 requires_grad；转换到整数类型时关闭跟踪。
    """
    # TODO(G01)
    target = np.dtype(dtype)
    data = tensor.data.astype(target, copy=True)
    requires_grad = tensor.requires_grad and np.issubdtype(target, np.floating)
    return Tensor(data, requires_grad=requires_grad)
