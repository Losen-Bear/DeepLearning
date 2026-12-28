"""G10 配置驱动 CNN 及形状参数摘要。"""

import math
from numbers import Integral

from ...runtime.composition import Composed


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _check_shape(shape):
    try:
        values = tuple(shape)
    except TypeError:
        raise ValueError("in_shape must be a (C,H,W) sequence")
    if len(values) != 3:
        raise ValueError("in_shape must be a (C,H,W) sequence")
    return tuple(_positive_int(value, "in_shape entry") for value in values)


def build_configurable_cnn(api, in_shape, layers):
    """按配置字典顺序组装 CNN，并返回模型与逐层摘要。

    参数 api：提供 conv2d(cin,cout)、pool2d()、linear(i,o) 工厂及 relu、flatten 调用；
    in_shape=(C,H,W) 不含 batch 轴；layers：配置字典列表，type 接受 conv/pool/relu/flatten/linear，
    conv 用 out_channels（固定 3×3 valid），pool 固定窗口 2/步长 2，linear 用 out_features
    （前面必须已得到一维特征形状）。不支持的 type 或尺寸/通道/顺序非法时抛 ValueError。
    返回 (model, summary)：model 可调用且登记所有参数层；summary 为列表，
    每项含 type（str）、output_shape（list，不含 batch）、parameters（int），
    与实际创建的层配置一致，不得按测试样例硬编码。
    """
    # TODO(G10)
    feature_shape = _check_shape(in_shape)
    try:
        entries = list(layers)
    except TypeError:
        raise ValueError("layers must be a sequence of configuration dicts")

    operations = []
    summary = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each layer configuration must be a dict")
        kind = entry.get("type")
        parameters = 0
        if kind == "conv":
            if len(feature_shape) != 3:
                raise ValueError("conv requires a (C,H,W) feature map")
            channels, height, width = feature_shape
            if height < 3 or width < 3:
                raise ValueError("3x3 conv requires spatial dimensions >= 3")
            out_channels = _positive_int(entry.get("out_channels"), "out_channels")
            layer = api.conv2d(channels, out_channels)
            output_shape = (out_channels, height - 2, width - 2)
            parameters = out_channels * channels * 3 * 3 + out_channels
        elif kind == "pool":
            if len(feature_shape) != 3:
                raise ValueError("pool requires a (C,H,W) feature map")
            channels, height, width = feature_shape
            if height < 2 or width < 2:
                raise ValueError("2x2 pool requires spatial dimensions >= 2")
            layer = api.pool2d()
            output_shape = (channels, height // 2, width // 2)
        elif kind == "relu":
            layer = api.relu
            output_shape = feature_shape
        elif kind == "flatten":
            if len(feature_shape) != 3:
                raise ValueError("flatten requires a (C,H,W) feature map")
            layer = api.flatten
            output_shape = (
                feature_shape[0] * feature_shape[1] * feature_shape[2],
            )
        elif kind == "linear":
            if len(feature_shape) != 1:
                raise ValueError("linear requires an already flattened feature shape")
            out_features = _positive_int(entry.get("out_features"), "out_features")
            layer = api.linear(feature_shape[0], out_features)
            output_shape = (out_features,)
            parameters = feature_shape[0] * out_features + out_features
        else:
            raise ValueError(f"unsupported layer type: {kind!r}")

        operations.append(layer)
        summary.append(
            {
                "type": kind,
                "output_shape": list(output_shape),
                "parameters": int(parameters),
            }
        )
        feature_shape = output_shape

    def run(x):
        for operation in operations:
            x = operation(x)
        return x

    return Composed(run, children=operations), summary
