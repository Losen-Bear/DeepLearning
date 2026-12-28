"""G08 课程约定的 3x3 有效卷积。"""
 
from .general_conv import GeneralConv2d
 
 
class Conv2dOp(GeneralConv2d):
    def forward(self, inputs, *, attrs):
        """课程版 3×3 卷积前向：仅接收 3×3 核。
 
        参数 inputs=(x, weight, bias)：与 GeneralConv2d 一致，weight 的 Kh=Kw=3，
        其他核尺寸抛 ValueError；attrs 恒为 {}（继承 stride/padding 配置）。
        返回 (outputs, cache)：outputs=(y,)；cache 与 GeneralConv2d 一致。
        """
        # TODO(G08)
        """课程模板的原始占位语句。
        raise NotImplementedError("G08: Conv2dOp.forward")
        """
        _, weight, _ = inputs
        if weight.shape[-2:] != (3, 3):
            raise ValueError("Conv2dOp requires a 3x3 kernel")
        return super().forward(inputs, attrs=attrs)
 
 
def conv2d(apply_fn, x, weight, bias):
    """通过注入的 apply_fn 调用 3×3 卷积算子并解包唯一输出。
 
    参数 apply_fn：可调用对象（如 apply(Conv2dOp(), ...) 的封装，测试会注入可记录调用的函数）；
    x、weight、bias：输入 Tensor。调用 apply_fn 并返回输出 Tensor 本身，而非单元素元组。
    """
    # TODO(G08)
    """课程模板的原始占位语句。
    raise NotImplementedError("G08: conv2d")
    """
    (output,) = apply_fn(Conv2dOp(), x, weight, bias)
    return output