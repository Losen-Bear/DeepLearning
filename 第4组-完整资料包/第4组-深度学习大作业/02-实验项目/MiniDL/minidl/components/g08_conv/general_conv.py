"""G08 向量化滑窗卷积与重叠相加反向。"""
 
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
 
 
class GeneralConv2d:
    def __init__(self, stride=1, padding=0):
        """构造通用二维卷积算子并校验超参数。
 
        参数 stride：整数步长，默认 1，必须 >0；padding：整数填充，默认 0，必须 >=0；
        违规抛 ValueError（不要求 dilation/groups）。保存配置供 forward/backward 使用。
        """
        # TODO(G08)
        """课程模板的原始占位语句。
        raise NotImplementedError("G08: GeneralConv2d.__init__")
        """
        if (
            not isinstance(stride, (int, np.integer))
            or isinstance(stride, bool)
            or stride <= 0
        ):
            raise ValueError("stride must be a positive integer")
        if (
            not isinstance(padding, (int, np.integer))
            or isinstance(padding, bool)
            or padding < 0
        ):
            raise ValueError("padding must be a non-negative integer")
        self.stride = int(stride)
        self.padding = int(padding)
 
    def forward(self, inputs, *, attrs):
        """计算批量多通道互相关式二维卷积（卷积核不翻转）。
 
        参数 inputs=(x, weight, bias)：x 为 (N,Cin,H,W)，weight 为 (Cout,Cin,Kh,Kw)（支持非方形核），
        bias 为 (Cout,)；attrs 恒为 {}。通道、偏置与空间尺寸必须匹配，输出尺寸
        floor((H+2p-Kh)/s)+1（宽度同理）必须为正，否则抛 ValueError。
        返回 (outputs, cache)：outputs=(y,)；cache 记录 x、weight 及配置等反向信息。
        """
        # TODO(G08)
        """课程模板的原始占位语句。
        raise NotImplementedError("G08: GeneralConv2d.forward")
        """
        x, weight, bias = inputs
        if x.ndim != 4 or weight.ndim != 4:
            raise ValueError("x and weight must be four-dimensional")
 
        _, in_channels, height, width = x.shape
        out_channels, weight_channels, kernel_height, kernel_width = weight.shape
        if in_channels != weight_channels:
            raise ValueError("x and weight must have matching input channels")
        if bias.shape != (out_channels,):
            raise ValueError("bias must have one entry per output channel")
        if kernel_height < 1 or kernel_width < 1:
            raise ValueError("kernel dimensions must be positive")
 
        stride, padding = self.stride, self.padding
        if height + 2 * padding < kernel_height or width + 2 * padding < kernel_width:
            raise ValueError("kernel must fit within the padded input")
        x_padded = x
        if padding:
            x_padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
 
        # 窗口形状为 (N, Cin, Hout, Wout, Kh, Kw)。
        windows = sliding_window_view(x_padded, (kernel_height, kernel_width), axis=(-2, -1))
        windows = windows[:, :, ::stride, ::stride]
        y = np.einsum("nchwij,ocij->nohw", windows, weight, optimize=True)
        y = y + bias[None, :, None, None]
        cache = (windows, weight, x.shape, stride, padding)
        return (y,), cache
 
    def backward(self, cache, output_grads):
        """GeneralConv2d 的向量—雅可比积（x/weight/bias 三路梯度）。
 
        参数 cache：forward 返回的缓存；output_grads=(dy,) 与输出一一对应。
        返回 (dx, dweight, dbias)：形状与各输入一致；跨样本与空间位置的权重/偏置梯度汇总，
        输入梯度在重叠感受野处累加并剔除填充位置；不得原地修改传入的梯度数组。
        """
        # TODO(G08)
        """课程模板的原始占位语句。
        raise NotImplementedError("G08: GeneralConv2d.backward")
        """
        windows, weight, x_shape, stride, padding = cache
        (dy,) = output_grads
        batch_size, in_channels, height, width = x_shape
        out_height, out_width, kernel_height, kernel_width = windows.shape[2:]
        if dy.shape != (batch_size, weight.shape[0], out_height, out_width):
            raise ValueError("dy must have the same shape as the convolution output")
 
        dweight = np.einsum("nohw,nchwij->ocij", dy, windows, optimize=True)
        dbias = dy.sum(axis=(0, 2, 3))
        dx_padded = np.zeros(
            (batch_size, in_channels, height + 2 * padding, width + 2 * padding),
            dtype=np.result_type(dy, weight),
        )
        # 按核内偏移写回每个窗口的输入梯度，重叠位置用加法汇总。
        for row in range(kernel_height):
            rows = slice(row, row + out_height * stride, stride)
            for col in range(kernel_width):
                cols = slice(col, col + out_width * stride, stride)
                dx_padded[:, :, rows, cols] += np.einsum(
                    "nohw,oc->nchw", dy, weight[:, :, row, col], optimize=True
                )
 
        dx = dx_padded[:, :, padding : padding + height, padding : padding + width]
        return dx, dweight, dbias