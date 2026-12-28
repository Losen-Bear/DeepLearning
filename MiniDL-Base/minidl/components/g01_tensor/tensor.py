"""G01 框架标准 NumPy 张量容器与运算入口。"""

import numpy as np


class Tensor:
    def __init__(self, data, requires_grad=False):
        """初始化张量：保存独立 NumPy 数据并建立梯度/图状态。

        参数 data：数组类输入，内部保存为独立副本；requires_grad：是否跟踪梯度，默认 False。
        仅浮点数据允许 requires_grad=True，其他类型请求梯度时抛 TypeError。
        对象维护 data、requires_grad、grad、_node、_slot；初始 grad、_node、_slot 均为 None。
        """
        # TODO(G01)
        self.data = np.array(data, copy=True)
        requires_grad = bool(requires_grad)
        if requires_grad and not np.issubdtype(self.data.dtype, np.floating):
            raise TypeError(
                "requires_grad=True is only supported for floating point data, "
                f"got dtype {self.data.dtype}"
            )
        self.requires_grad = requires_grad
        self.grad = None
        self._node = None
        self._slot = None

    @property
    def shape(self):
        """只读属性：返回底层 data 的形状。

        无参数；返回 data.shape（NumPy 尺寸元组），不修改数据。
        """
        # TODO(G01)
        return self.data.shape

    @property
    def ndim(self):
        """只读属性：返回底层 data 的维数。

        无参数；返回 data.ndim（整数），不修改数据。
        """
        # TODO(G01)
        return self.data.ndim

    @property
    def dtype(self):
        """只读属性：返回底层 data 的 NumPy 数据类型。

        无参数；返回 data.dtype，不修改数据。
        """
        # TODO(G01)
        return self.data.dtype

    def zero_grad(self):
        """清空梯度：仅把 grad 置为 None。

        无参数、无返回值；不改变 data 与 requires_grad 跟踪状态。
        """
        # TODO(G01)
        self.grad = None

    def backward(self, seed=None):
        """转交统一反向入口，从本张量开始反向传播。

        参数 seed：可选上游梯度，默认 None（标量场景默认种子为 1）。
        非标量必须显式给出同形状 seed，否则抛 ValueError；种子形状不一致同样报 ValueError。
        仅对跟踪梯度的对象有效；无返回值，梯度写入各叶子张量的 grad。
        """
        # TODO(G01)
        from ..g03_autograd.engine import backward as _backward

        return _backward(self, seed)

    def item(self):
        """返回单元素数据的 Python 标量。

        无参数；要求 data 只含一个元素，返回对应 Python 标量。
        """
        # TODO(G01)
        return self.data.item()

    def numpy(self):
        """返回不共享数据的 ndarray 副本。

        无参数；返回 data 的独立 NumPy 副本，修改副本不影响张量数据。
        """
        # TODO(G01)
        return self.data.copy()

    def __len__(self):
        """返回第一维长度。

        无参数；等价于 data.shape[0]，供 len(t) 使用。
        """
        # TODO(G01)
        return self.data.shape[0]

    def __repr__(self):
        """返回包含数据与跟踪状态的可读文本。

        无参数；返回 str，内容需体现 data 与 requires_grad 等状态。
        """
        # TODO(G01)
        return (
            f"Tensor(data={self.data!r}, requires_grad={self.requires_grad})"
        )

    def __add__(self, other):
        """可求导加法：self + other。

        参数 other：Tensor 或标量；返回通过公共 functional 接口得到的结果 Tensor，
        保留计算图连接，不能直接包装为无图数组；__radd__ 别名保持有效。
        """
        # TODO(G01)
        from ...functional import add

        return add(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        """可求导减法：self - other。

        参数 other：Tensor 或标量；返回保留计算图连接的结果 Tensor。
        """
        # TODO(G01)
        from ...functional import sub

        return sub(self, other)

    def __rsub__(self, other):
        """右操作数减法：other - self，保持操作数顺序。

        参数 other：Tensor 或标量；返回保留计算图连接的结果 Tensor。
        """
        # TODO(G01)
        from ...functional import sub

        return sub(other, self)

    def __mul__(self, other):
        """可求导乘法：self * other，保持广播语义。

        参数 other：Tensor 或标量；返回保留计算图连接的结果 Tensor；__rmul__ 别名保持有效。
        """
        # TODO(G01)
        from ...functional import mul

        return mul(self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        """可求导除法：self / other。

        参数 other：Tensor 或标量；返回保留计算图连接的结果 Tensor。
        """
        # TODO(G01)
        from ...functional import div

        return div(self, other)

    def __rtruediv__(self, other):
        """右操作数除法：other / self，保持操作数顺序。

        参数 other：Tensor 或标量；返回保留计算图连接的结果 Tensor。
        """
        # TODO(G01)
        from ...functional import div

        return div(other, self)

    def __neg__(self):
        """可求导的逐元素相反数：-self。

        无额外参数；返回保留计算图连接的结果 Tensor。
        """
        # TODO(G01)
        from ...functional import mul

        return mul(self, -1.0)

    def __matmul__(self, other):
        """可求导矩阵乘：self @ other。

        参数 other：Tensor；通过公共矩阵乘接口返回结果 Tensor，保留图连接。
        """
        # TODO(G01)
        from ...functional import matmul

        return matmul(self, other)

    def __getitem__(self, key):
        """支持当前约定的时间切片并保留图连接。

        参数 key：仅接受 [:, time, :] 形式的时间维切片。
        返回切片后的结果 Tensor，通过公共接口保留求导连接。
        """
        # TODO(G01)
        if not (isinstance(key, tuple) and len(key) == 3):
            raise IndexError("Tensor.__getitem__ only supports [:, time, :] slicing")
        from ...functional import slice_time

        return slice_time(self, key[1])

    def reshape(self, *shape):
        """通过公共变形接口返回新形状 Tensor。

        参数 *shape：目标形状，可变位置参数（如 t.reshape(2, 3)）。
        返回保留计算图连接的结果 Tensor。
        """
        # TODO(G01)
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        from ...functional import reshape

        return reshape(self, tuple(shape))

    def transpose(self, *axes):
        """通过公共轴变换接口返回调整轴序后的 Tensor。

        参数 *axes：可变位置参数；不传时默认反转轴序，支持 t.transpose(1, 0) 与 t.transpose((1, 0))。
        不要实现名为 axes 的关键字参数；返回保留计算图连接的结果 Tensor。
        """
        # TODO(G01)
        if len(axes) == 0:
            axes = tuple(reversed(range(self.ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        from ...functional import transpose

        return transpose(self, tuple(axes))

    @property
    def T(self):
        """只读属性：返回转置 Tensor。

        等价于反转轴序；返回保留计算图连接的结果 Tensor。
        """
        # TODO(G01)
        return self.transpose()

    def sum(self, axis=None, keepdims=False):
        """通过公共 sum 接口沿指定轴归约。

        参数 axis：归约轴，默认 None（归约全部元素）；keepdims：是否保留归约维，默认 False。
        返回保留计算图连接的结果 Tensor，原样传递 axis/keepdims。
        """
        # TODO(G01)
        from ...functional import sum as _sum

        return _sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims=False):
        """通过公共 mean 接口沿指定轴归约。

        参数 axis：归约轴，默认 None（归约全部元素）；keepdims：是否保留归约维，默认 False。
        返回保留计算图连接的结果 Tensor，原样传递 axis/keepdims。
        """
        # TODO(G01)
        from ...functional import mean

        return mean(self, axis=axis, keepdims=keepdims)

    def detach(self):
        """返回与原张量共享 data、关闭跟踪的新 Tensor。

        无参数；结果 requires_grad=False，无计算图关联、无已有梯度；不得实现为数据副本。
        """
        # TODO(G01)
        from .ownership import detach_tensor

        return detach_tensor(self)

    def clone(self):
        """返回数据独立的新叶子 Tensor，保留跟踪开关。

        无参数；requires_grad 沿用原值，grad、_node、_slot 均为 None，不复制已有梯度；
        修改副本不得影响原数据。
        """
        # TODO(G01)
        from .ownership import clone_tensor

        return clone_tensor(self)
