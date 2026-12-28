"""G04 形状变换算子：前向计算与反向梯度还原。"""

import numpy as np


class Reshape:
    def forward(self, inputs, *, attrs):
        """把输入变形为 attrs['shape'] 指定的新形状。

        参数 inputs=(x,)：单个 NumPy 数组；attrs：必传 shape（目标形状）。
        返回 (outputs, cache)：outputs=(y,)，y 元素总数与 x 一致；
        cache 记录 x 原形状等信息，不得原地修改输入。
        """
        # TODO(G04)
        x = np.asarray(inputs[0])
        shape = attrs["shape"]
        output = np.reshape(x, shape)
        cache = {"shape": x.shape}
        return (output,), cache

    def backward(self, cache, output_grads):
        """Reshape 的向量—雅可比积：把梯度恢复为 x 的原始形状。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx,)：dx 形状等于 x 原形状；不得原地修改传入的梯度数组。
        """
        # TODO(G04)
        dy = np.asarray(output_grads[0])
        return (np.reshape(dy, cache["shape"]).copy(),)


class Transpose:
    def forward(self, inputs, *, attrs):
        """按 attrs.axes 轴置换输入；axes 省略时默认反转轴序。

        参数 inputs=(x,)：单个 NumPy 数组；attrs：axes（轴顺序，可省略）。
        返回 (outputs, cache)：outputs=(y,)，y 为轴置换结果；
        cache 记录实际使用的轴序，不得原地修改输入。
        """
        # TODO(G04)
        x = np.asarray(inputs[0])
        axes = attrs.get("axes", None)
        if axes is None:
            axes = tuple(range(x.ndim - 1, -1, -1))
        else:
            axes = tuple(int(axis) % x.ndim for axis in axes)
        output = np.transpose(x, axes)
        cache = {"axes": axes, "shape": x.shape}
        return (output,), cache

    def backward(self, cache, output_grads):
        """Transpose 的向量—雅可比积：对梯度应用逆轴变换。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx,)：dx 形状等于 x 原形状；不得原地修改传入的梯度数组。
        """
        # TODO(G04)
        dy = np.asarray(output_grads[0])
        inverse = tuple(np.argsort(cache["axes"]))
        return (np.array(np.transpose(dy, inverse), copy=True),)


class SliceTime:
    def forward(self, inputs, *, attrs):
        """从时间序列中取出 attrs.time 指定的时间位置切片。

        参数 inputs=(xs,)：形状 (B,T,D) 的 NumPy 数组；attrs：必传 time（时间位置）。
        返回 (outputs, cache)：outputs=(x_t,)，形状 (B,D)；
        cache 记录 time 等信息，不得原地修改输入。
        """
        # TODO(G04)
        xs = np.asarray(inputs[0])
        time = attrs["time"]
        output = xs[:, time, :]
        cache = {"shape": xs.shape, "time": time}
        return (output,), cache

    def backward(self, cache, output_grads):
        """SliceTime 的向量—雅可比积：梯度只落在被选中的时间位置。

        参数 cache：forward 返回的缓存；output_grads=(dx_t,) 与输出一一对应。
        返回 (dxs,)：形状 (B,T,D)，仅 time 位置为传入梯度，其余位置为零；
        不得原地修改传入的梯度数组。
        """
        # TODO(G04)
        dy = np.asarray(output_grads[0])
        d_xs = np.zeros(cache["shape"], dtype=dy.dtype)
        d_xs[:, cache["time"], :] = dy
        return (d_xs,)


class Join:
    def __init__(self, kind):
        """构造拼接算子并校验方式。

        参数 kind：字符串，仅接受 stack（新增轴）/concat（拼已有轴），其他取值抛 ValueError。
        保存该配置供 forward/backward 使用。
        """
        # TODO(G04)
        if kind not in ("stack", "concat"):
            raise ValueError("Join kind must be 'stack' or 'concat'")
        self.kind = kind

    def forward(self, inputs, *, attrs):
        """沿 attrs.axis（默认 0）合并多个输入数组。

        参数 inputs=(x1, x2, ...)：多个 NumPy 数组；attrs：axis 默认 0。
        stack 新增轴、concat 拼已有轴；返回 (outputs, cache)：outputs=(y,)，
        cache 记录输入个数与形状等信息，不得原地修改输入。
        """
        # TODO(G04)
        arrays = tuple(np.asarray(value) for value in inputs)
        axis = int(attrs.get("axis", 0))
        if self.kind == "stack":
            axis %= arrays[0].ndim + 1
            output = np.stack(arrays, axis=axis)
            sizes = (1,) * len(arrays)
        else:
            axis %= arrays[0].ndim
            output = np.concatenate(arrays, axis=axis)
            sizes = tuple(array.shape[axis] for array in arrays)
        cache = {"axis": axis, "sizes": sizes, "shapes": tuple(array.shape for array in arrays)}
        return (output,), cache

    def backward(self, cache, output_grads):
        """Join 的向量—雅可比积：按输入顺序拆回全部梯度。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx1, dx2, ...)：与 inputs 等长，各项形状等于对应原输入；
        不得原地修改传入的梯度数组。
        """
        # TODO(G04)
        dy = np.asarray(output_grads[0])
        axis = cache["axis"]
        if self.kind == "stack":
            return tuple(np.array(np.take(dy, index, axis=axis), copy=True) for index in range(len(cache["sizes"])))
        cuts = np.cumsum(cache["sizes"])[:-1]
        parts = np.split(dy, cuts, axis=axis) if len(cache["sizes"]) > 1 else [dy]
        return tuple(np.array(part, copy=True) for part in parts)


class Split:
    def forward(self, inputs, *, attrs):
        """按 attrs.sections 沿 attrs.axis（默认 -1）拆分输入为多路输出。

        参数 inputs=(x,)：单个 NumPy 数组；attrs：必传 sections（整数表示沿该轴等分的段数，
        序列表示各段长度），axis 默认 -1。
        返回 (outputs, cache)：outputs=(y1, y2, ...) 为多输出元组，保持拆分顺序；
        cache 记录 axis、sections 等信息，不得原地修改输入。
        """
        # TODO(G04)
        x = np.asarray(inputs[0])
        sections = attrs["sections"]
        axis = int(attrs.get("axis", -1))
        if isinstance(sections, (int, np.integer)):
            sections = int(sections)
            outputs = np.split(x, sections, axis=axis)
            count = sections
        else:
            sections = tuple(int(size) for size in sections)
            cuts = np.cumsum(sections)[:-1]
            outputs = np.split(x, cuts, axis=axis)
            count = len(sections)
        cache = {"axis": axis, "sections": sections, "count": count, "shape": x.shape}
        return tuple(outputs), cache

    def backward(self, cache, output_grads):
        """Split 的向量—雅可比积：把各输出梯度按原顺序合回单个输入梯度。

        参数 cache：forward 返回的缓存；output_grads=(dy1, dy2, ...) 与各输出一一对应。
        返回 (dx,)：dx 形状等于原输入 x；不得原地修改传入的梯度数组。
        """
        # TODO(G04)
        if len(output_grads) != cache["count"]:
            raise ValueError("Split expects one gradient per output")
        axes = cache["axis"] % len(cache["shape"])
        d_x = np.concatenate([np.asarray(gradient) for gradient in output_grads], axis=axes)
        return (np.array(d_x, copy=True),)
