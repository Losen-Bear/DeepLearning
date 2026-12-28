"""G18 独立编码块与递归参数登记。"""

from numbers import Integral

from ...runtime.composition import Composed


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def build_encoder_stack(api, model_width, heads, ffn_width, depth):
    """按顺序堆叠 depth 个相互独立的 Encoder 块。

    参数 api：提供 encoder_block 工厂；model_width/heads/ffn_width：块配置；
    depth：正整数，非法时抛 ValueError。必须调用 api.encoder_block 创建 depth 个
    不同实例，重复复用同一个块对象冒充多层时抛 ValueError。
    返回模型：可调用 (x, blocked=None) 并输出 (B,T,D)，通过 .blocks 暴露
    按顺序的块元组；块经公共 Composed 登记，参数可枚举、train/eval 可传播。
    """
    # TODO(G18)
    width = _positive_int(model_width, "model_width")
    head_count = _positive_int(heads, "heads")
    ffn = _positive_int(ffn_width, "ffn_width")
    count = _positive_int(depth, "depth")

    blocks = tuple(api.encoder_block(width, head_count, ffn) for _ in range(count))
    if len({id(block) for block in blocks}) != count:
        raise ValueError("encoder blocks must be distinct instances")

    def run(x, blocked=None):
        for block in blocks:
            x = block(x, blocked)
        return x

    model = Composed(run, children=blocks)
    model.blocks = blocks
    return model
