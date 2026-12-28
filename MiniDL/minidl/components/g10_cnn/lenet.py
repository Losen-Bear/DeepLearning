"""G10 注入式 API 组装的 LeNet 图像分类器。"""

from ...runtime.composition import Composed
from .builder import _check_shape, _positive_int


def build_lenet(api, in_shape, nclass):
    """用层工厂组装 LeNet 风格分类网络。

    参数 api：提供 conv2d(cin,cout)、pool2d()、linear(i,o)、relu、flatten 等工厂/图操作，
    以及 regularized、batch_norm2d、dropout；in_shape=(C,H,W) 不含 batch 轴；nclass：类别数。
    结构：3×3 valid 卷积(通道 4)→ReLU→2×2 池化→同类卷积(通道 8)→ReLU→池化→
    Flatten→Linear 分类头，输出 (N,nclass)。api.regularized 为真时两处卷积后接
    batch_norm2d、Flatten 后接 p=0.1 的 dropout，否则不创建。
    空间尺寸不足以通过两段卷积池化或类别数非法时抛 ValueError；
    返回可调用模型并登记所有参数层，不能只返回无参数树的闭包。
    """
    # TODO(G10)
    channels, height, width = _check_shape(in_shape)
    nclass = _positive_int(nclass, "nclass")
    if height < 3 or width < 3:
        raise ValueError("input is too small for the first 3x3 convolution")
    height, width = height - 2, width - 2
    if height < 2 or width < 2:
        raise ValueError("input is too small for the first 2x2 pooling")
    height, width = height // 2, width // 2
    if height < 3 or width < 3:
        raise ValueError("input is too small for the second 3x3 convolution")
    height, width = height - 2, width - 2
    if height < 2 or width < 2:
        raise ValueError("input is too small for the second 2x2 pooling")
    height, width = height // 2, width // 2

    regularized = bool(getattr(api, "regularized", False))
    layers = [api.conv2d(channels, 4)]
    if regularized:
        layers.append(api.batch_norm2d(4))
    layers.extend([api.relu, api.pool2d()])
    layers.append(api.conv2d(4, 8))
    if regularized:
        layers.append(api.batch_norm2d(8))
    layers.extend([api.relu, api.pool2d(), api.flatten])
    if regularized:
        layers.append(api.dropout(0.1))
    layers.append(api.linear(8 * height * width, nclass))

    def run(x):
        for layer in layers:
            x = layer(x)
        return x

    return Composed(run, children=layers)


def train_demo(api, batch_source):
    """构建网络并转交训练入口。

    参数 api：提供 in_shape、nclass 与 train(model, batch_source)；batch_source：批次数据源。
    先构建 api.in_shape/api.nclass 对应的模型，再调用 api.train(model, batch_source)
    并返回其结果；本函数自身不做局部反向。
    """
    # TODO(G10)
    model = build_lenet(api, api.in_shape, api.nclass)
    return api.train(model, batch_source)
