"""G21 NCHW 最近邻与半像素双线性上采样。"""
import numpy as np


def positive_pair(value, name="scale_factor", minimum=1):
    values = (value, value) if isinstance(value, (int, np.integer)) else value
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"{name} must be an integer or pair")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < minimum for v in values):
        raise ValueError(f"Invalid {name}")
    return tuple(int(v) for v in values)


def image_input(x):
    x = np.asarray(x)
    if x.ndim != 4 or min(x.shape) < 1:
        raise ValueError("Expected nonempty NCHW input")
    return x


def _bilinear_coordinates(size, scale):
    """把输出下标映射为 half-pixel 下的输入下标与插值权重。"""
    source = (np.arange(size * scale, dtype=np.float64) + 0.5) / scale - 0.5
    source = np.clip(source, 0.0, size - 1.0)
    lower = np.floor(source).astype(np.int64)
    upper = np.minimum(lower + 1, size - 1)
    fraction = source - lower
    return lower, upper, fraction


class NearestUpsample2d:
    def __init__(self, scale_factor=2):
        """构造最近邻上采样算子并校验倍数。

        参数 scale_factor：正整数或 (sh,sw) 正整数对，默认 2，非法时抛 ValueError
        （经 positive_pair 校验）。保存每轴倍数供 forward/backward 使用。
        """
        # TODO(G21)
        self.scale = positive_pair(scale_factor, "scale_factor", 1)

    def forward(self, inputs, *, attrs):
        """按最近邻复制方式放大 NCHW 输入。

        参数 inputs=(x,)：浮点 NCHW 数组（各维为正）；attrs 恒为 {}（配置在构造时给出）。
        返回 (outputs, cache)：outputs=(y,)，形状 (N,C,H*sh,W*sw)；
        cache 记录输入形状与倍数，不得原地修改输入。
        """
        # TODO(G21)
        x = image_input(inputs[0])
        sh, sw = self.scale
        y = np.repeat(np.repeat(x, sh, axis=2), sw, axis=3)
        cache = {"input_shape": x.shape, "scale": self.scale}
        return (y,), cache

    def backward(self, cache, output_grads):
        """NearestUpsample2d 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应，
        形状错误时抛 ValueError。
        返回 (dx,)：与 x 同形状，所有对应输入位置的贡献都要累计；
        不得原地修改传入的梯度数组。
        """
        # TODO(G21)
        n, c, h, w = cache["input_shape"]
        sh, sw = cache["scale"]
        dy = np.asarray(output_grads[0])
        if dy.shape != (n, c, h * sh, w * sw):
            raise ValueError("NearestUpsample2d gradient shape does not match its output")
        dx = dy.reshape(n, c, h, sh, w, sw).sum(axis=(3, 5))
        return (dx,)


class BilinearUpsample2d:
    def __init__(self, scale_factor=2):
        """构造双线性上采样算子并校验倍数。

        参数 scale_factor：正整数或 (sh,sw) 正整数对，默认 2，非法时抛 ValueError。
        固定 half-pixel / align_corners=False 约定；保存每轴倍数供 forward/backward 使用。
        """
        # TODO(G21)
        self.scale = positive_pair(scale_factor, "scale_factor", 1)

    def forward(self, inputs, *, attrs):
        """按 half-pixel 双线性插值放大 NCHW 输入。

        参数 inputs=(x,)：浮点 NCHW 数组；attrs 恒为 {}。
        输出坐标映射 (i+0.5)/scale-0.5，越界夹到边界；支持单行/单列、
        非等倍放大和倍数 1。返回 (outputs, cache)：outputs=(y,)，形状 (N,C,H*sh,W*sw)；
        cache 记录输入形状、倍数与插值坐标，不得原地修改输入。
        """
        # TODO(G21)
        x = image_input(inputs[0])
        n, c, h, w = x.shape
        sh, sw = self.scale
        y_low, y_high, wy = _bilinear_coordinates(h, sh)
        x_low, x_high, wx = _bilinear_coordinates(w, sw)
        wy_low = (1.0 - wy)[:, None]
        wy_high = wy[:, None]
        wx_low = (1.0 - wx)[None, :]
        wx_high = wx[None, :]
        y = (
            wy_low * wx_low * x[:, :, y_low[:, None], x_low[None, :]]
            + wy_low * wx_high * x[:, :, y_low[:, None], x_high[None, :]]
            + wy_high * wx_low * x[:, :, y_high[:, None], x_low[None, :]]
            + wy_high * wx_high * x[:, :, y_high[:, None], x_high[None, :]]
        )
        cache = {
            "input_shape": x.shape,
            "scale": self.scale,
            "y_low": y_low,
            "y_high": y_high,
            "wy": wy,
            "x_low": x_low,
            "x_high": x_high,
            "wx": wx,
        }
        return (y,), cache

    def backward(self, cache, output_grads):
        """BilinearUpsample2d 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应，
        形状错误时抛 ValueError。
        返回 (dx,)：与 x 同形状，按插值权重把梯度分配并累计到对应输入位置，
        不忽略边界、不重新抽样；不得原地修改传入的梯度数组。
        """
        # TODO(G21)
        n, c, h, w = cache["input_shape"]
        sh, sw = cache["scale"]
        dy = np.asarray(output_grads[0])
        if dy.shape != (n, c, h * sh, w * sw):
            raise ValueError("BilinearUpsample2d gradient shape does not match its output")
        y_low, y_high = cache["y_low"], cache["y_high"]
        x_low, x_high = cache["x_low"], cache["x_high"]
        wy, wx = cache["wy"], cache["wx"]
        dx = np.zeros((n, c, h, w), dtype=np.result_type(dy.dtype, np.float64))
        batch = np.arange(n)[:, None, None, None]
        channel = np.arange(c)[None, :, None, None]
        rows_low = y_low[None, None, :, None]
        rows_high = y_high[None, None, :, None]
        cols_low = x_low[None, None, None, :]
        cols_high = x_high[None, None, None, :]
        wy_low = (1.0 - wy)[None, None, :, None]
        wy_high = wy[None, None, :, None]
        wx_low = (1.0 - wx)[None, None, None, :]
        wx_high = wx[None, None, None, :]
        np.add.at(dx, (batch, channel, rows_low, cols_low), dy * wy_low * wx_low)
        np.add.at(dx, (batch, channel, rows_low, cols_high), dy * wy_low * wx_high)
        np.add.at(dx, (batch, channel, rows_high, cols_low), dy * wy_high * wx_low)
        np.add.at(dx, (batch, channel, rows_high, cols_high), dy * wy_high * wx_high)
        return (dx,)
