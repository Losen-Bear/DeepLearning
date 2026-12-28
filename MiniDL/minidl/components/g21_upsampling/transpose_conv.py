"""G21 NCHW 转置卷积，权重为四维布局。"""
import numpy as np
from .upsampling import positive_pair, image_input


class ConvTranspose2dOp:
    def __init__(self, stride=1, padding=0, output_padding=0):
        """构造转置卷积算子并校验配置。

        参数 stride：正整数或整数对，默认 1；padding、output_padding：非负整数或整数对，
        默认 0；output_padding 每轴必须严格小于 stride，违规抛 ValueError
        （不要求 dilation/groups）。保存配置供 forward/backward 使用。
        """
        # TODO(G21)
        self.stride = positive_pair(stride, "stride", 1)
        self.padding = positive_pair(padding, "padding", 0)
        self.output_padding = positive_pair(output_padding, "output_padding", 0)
        if any(extra >= step for extra, step in zip(self.output_padding, self.stride)):
            raise ValueError("output_padding must be smaller than stride")

    def forward(self, inputs, *, attrs):
        """计算 NCHW 转置卷积前向（权重通道顺序与普通卷积相反）。

        参数 inputs=(x, weight, bias)：x 为 NCHW；weight 为 (Cin,Cout,Kh,Kw)、
        bias 为 (Cout,)，支持非方形核；attrs 恒为 {}。通道/偏置不匹配或输出尺寸
        ((H-1)*sh-2*ph+Kh+oph，宽同理) 非正时抛 ValueError。
        返回 (outputs, cache)：outputs=(y,)；cache 按调用独立记录 x、weight、配置等，
        同一实例两次 forward 的缓存互不影响，不得原地修改输入。
        """
        # TODO(G21)
        if len(inputs) != 3:
            raise ValueError("ConvTranspose2dOp expects (x, weight, bias)")
        x = image_input(inputs[0])
        weight = np.asarray(inputs[1])
        bias = np.asarray(inputs[2])
        if weight.ndim != 4 or min(weight.shape) < 1:
            raise ValueError("Expected weight of shape (Cin, Cout, Kh, Kw)")
        if bias.ndim != 1:
            raise ValueError("Expected bias of shape (Cout,)")
        n, cin, h, w = x.shape
        weight_cin, cout, kh, kw = weight.shape
        if cin != weight_cin or bias.shape[0] != cout:
            raise ValueError("Channel or bias size does not match the input")
        sh, sw = self.stride
        ph, pw = self.padding
        oph, opw = self.output_padding
        out_h = (h - 1) * sh - 2 * ph + kh + oph
        out_w = (w - 1) * sw - 2 * pw + kw + opw
        if out_h <= 0 or out_w <= 0:
            raise ValueError("Transpose convolution output size must be positive")
        y = np.zeros((n, cout, out_h, out_w), dtype=np.result_type(x.dtype, weight.dtype, bias.dtype))
        y += bias.reshape(1, cout, 1, 1)
        for kernel_row in range(kh):
            rows = np.arange(h) * sh + kernel_row - ph
            keep_rows = (rows >= 0) & (rows < out_h)
            if not keep_rows.any():
                continue
            row_index = rows[keep_rows]
            for kernel_col in range(kw):
                cols = np.arange(w) * sw + kernel_col - pw
                keep_cols = (cols >= 0) & (cols < out_w)
                if not keep_cols.any():
                    continue
                col_index = cols[keep_cols]
                patch = x[:, :, keep_rows][:, :, :, keep_cols]
                contribution = np.einsum("ncij,co->noij", patch, weight[:, :, kernel_row, kernel_col])
                y[:, :, row_index[:, None], col_index[None, :]] += contribution
        cache = {
            "x": x,
            "weight": weight,
            "input_shape": x.shape,
            "weight_shape": weight.shape,
            "output_shape": y.shape,
            "stride": self.stride,
            "padding": self.padding,
        }
        return (y,), cache

    def backward(self, cache, output_grads):
        """ConvTranspose2dOp 的向量—雅可比积（三路梯度）。

        参数 cache：本次 forward 返回的缓存；output_grads=(dy,) 与输出一一对应，
        种子形状错误时抛 ValueError。
        返回 (dx, dweight, dbias)：形状与各输入一致，覆盖批量、多通道和非方形核，
        重叠位置贡献相加；不得只算 dx 而省略 dweight/dbias；
        不得原地修改传入的梯度数组。
        """
        # TODO(G21)
        x = cache["x"]
        weight = cache["weight"]
        n, cin, h, w = cache["input_shape"]
        _, cout, kh, kw = cache["weight_shape"]
        dy = np.asarray(output_grads[0])
        if dy.shape != cache["output_shape"]:
            raise ValueError("ConvTranspose2dOp gradient shape does not match its output")
        sh, sw = cache["stride"]
        ph, pw = cache["padding"]
        dtype = np.result_type(x.dtype, weight.dtype, dy.dtype)
        dx = np.zeros((n, cin, h, w), dtype=dtype)
        dweight = np.zeros((cin, cout, kh, kw), dtype=dtype)
        dbias = dy.sum(axis=(0, 2, 3))
        for kernel_row in range(kh):
            rows = np.arange(h) * sh + kernel_row - ph
            keep_rows = (rows >= 0) & (rows < cache["output_shape"][2])
            if not keep_rows.any():
                continue
            row_index = rows[keep_rows]
            input_rows = np.flatnonzero(keep_rows)
            for kernel_col in range(kw):
                cols = np.arange(w) * sw + kernel_col - pw
                keep_cols = (cols >= 0) & (cols < cache["output_shape"][3])
                if not keep_cols.any():
                    continue
                col_index = cols[keep_cols]
                input_cols = np.flatnonzero(keep_cols)
                patch = x[:, :, keep_rows][:, :, :, keep_cols]
                grad = dy[:, :, row_index[:, None], col_index[None, :]]
                dweight[:, :, kernel_row, kernel_col] = np.einsum("ncij,noij->co", patch, grad)
                dx[:, :, input_rows[:, None], input_cols[None, :]] += np.einsum(
                    "noij,co->ncij", grad, weight[:, :, kernel_row, kernel_col]
                )
        return dx, dweight, dbias
