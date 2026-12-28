"""G09 可配置 NCHW 池化，含重叠窗口。"""

import numpy as np


class GeneralPool2d:
    def __init__(self, kind, kernel, stride):
        """构造可配置池化算子并校验超参数。

        参数 kind：'max' 或 'avg'，其他取值抛 ValueError；
        kernel、stride：长度为 2 的正整数序列（(Kh,Kw) 与 (sh,sw)），非法时抛 ValueError。
        当前不要求 padding；保存配置供 forward/backward 使用。
        """
        # TODO(G09)
        if kind not in ("max", "avg"):
            raise ValueError("kind must be 'max' or 'avg'")
        for name, value in (("kernel", kernel), ("stride", stride)):
            try:
                values = tuple(value)
            except TypeError:
                values = ()
            if len(values) != 2 or any(
                not isinstance(item, (int, np.integer))
                or isinstance(item, bool)
                or item <= 0
                for item in values
            ):
                raise ValueError(
                    f"{name} must be a length-2 sequence of positive integers"
                )
        self.kind = kind
        self.kernel = (int(kernel[0]), int(kernel[1]))
        self.stride = (int(stride[0]), int(stride[1]))

    def forward(self, inputs, *, attrs):
        """对 NCHW 输入做最大/平均池化降采样。

        参数 inputs=(x,)：x 为 NCHW 的 NumPy 数组；attrs 恒为 {}。
        输出高度 floor((H-Kh)/sh)+1、宽度同理；窗口大于输入或配置非法时抛 ValueError。
        返回 (outputs, cache)：outputs=(y,)；cache 记录 x 形状与窗口配置等反向信息。
        """
        # TODO(G09)
        (x,) = inputs
        x = np.asarray(x)
        if x.ndim != 4:
            raise ValueError("Expected an NCHW input")
        n, c, h, w = x.shape
        kh, kw = self.kernel
        sh, sw = self.stride
        if kh > h or kw > w:
            raise ValueError("Pooling window larger than the input")
        out_h = (h - kh) // sh + 1
        out_w = (w - kw) // sw + 1
        if out_h <= 0 or out_w <= 0:
            raise ValueError("Pooling produces a non-positive output size")

        windows = np.empty((n, c, out_h, out_w, kh, kw), dtype=x.dtype)
        for i in range(kh):
            for j in range(kw):
                windows[:, :, :, :, i, j] = x[
                    :, :,
                    i : i + sh * out_h : sh,
                    j : j + sw * out_w : sw,
                ]
        flat = windows.reshape(n, c, out_h, out_w, kh * kw)

        cache = {
            "x_shape": x.shape,
            "kernel": self.kernel,
            "stride": self.stride,
            "out_h": out_h,
            "out_w": out_w,
        }
        if self.kind == "max":
            y = flat.max(axis=-1)
            cache["argmax"] = flat.argmax(axis=-1)
        else:
            y = flat.mean(axis=-1)
        return (y,), cache

    def backward(self, cache, output_grads):
        """GeneralPool2d 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx,)：与 x 同形状。max 只把梯度流向窗口最大值（并列时取按行展平后
        首次出现的位置，不复制给所有并列元素）；avg 将窗口梯度按 Kh*Kw 均分；
        不同窗口重叠处相加，未被完整窗口覆盖的位置梯度为零；不得原地修改传入的梯度数组。
        """
        # TODO(G09)
        (dy,) = output_grads
        dy = np.asarray(dy)
        x_shape = cache["x_shape"]
        kh, kw = cache["kernel"]
        sh, sw = cache["stride"]
        out_h, out_w = cache["out_h"], cache["out_w"]
        n, c, _, _ = x_shape
        if dy.shape != (n, c, out_h, out_w):
            raise ValueError("output gradient shape does not match the forward output")

        dtype = dy.dtype if dy.dtype.kind == "f" else np.float64
        dx = np.zeros(x_shape, dtype=dtype)
        if self.kind == "max":
            full = np.zeros((n, c, out_h, out_w, kh * kw), dtype=dtype)
            np.put_along_axis(
                full, cache["argmax"][..., None], dy[..., None], axis=-1
            )
            for i in range(kh):
                for j in range(kw):
                    dx[
                        :, :,
                        i : i + sh * out_h : sh,
                        j : j + sw * out_w : sw,
                    ] += full[..., i * kw + j]
        else:
            share = dy / float(kh * kw)
            for i in range(kh):
                for j in range(kw):
                    dx[
                        :, :,
                        i : i + sh * out_h : sh,
                        j : j + sw * out_w : sw,
                    ] += share
        return (dx,)
