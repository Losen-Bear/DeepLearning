"""G18 Pre-norm Transformer 编码器块。"""

from numbers import Integral

from ...runtime.composition import Composed


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def build_encoder_block(api, model_width, heads, ffn_width):
    """组装 Pre-LN Encoder 块（两次归一化 + 残差）。

    参数 api：提供 linear/layer_norm/multihead 工厂及 add、relu 图操作；
    model_width：模型宽度 D；heads：注意力头数；ffn_width：前馈层宽度 F。
    结构：LayerNorm→多头注意力→残差，再 LayerNorm→D→F→ReLU→D 前馈→残差；
    两份 LayerNorm 必须相互独立。构建时创建层并经公共 Composed 登记，
    前向保持 Tensor 图（不得 np.asarray(x) 或取 x.data），每次前向沿已有模型执行。
    """
    # TODO(G18)
    width = _positive_int(model_width, "model_width")
    head_count = _positive_int(heads, "heads")
    ffn = _positive_int(ffn_width, "ffn_width")

    attention_norm = api.layer_norm(width)
    attention = api.multihead(width, head_count)
    feed_forward_norm = api.layer_norm(width)
    feed_forward_in = api.linear(width, ffn)
    feed_forward_out = api.linear(ffn, width)

    def run(x, blocked=None):
        if len(x.shape) != 3 or x.shape[-1] != width:
            raise ValueError(f"encoder input must have shape (B,T,{width})")
        attended = attention(attention_norm(x), blocked)
        hidden = api.add(x, attended)
        expanded = api.relu(feed_forward_in(feed_forward_norm(hidden)))
        return api.add(hidden, feed_forward_out(expanded))

    return Composed(
        run,
        children=(
            attention_norm,
            attention,
            feed_forward_norm,
            feed_forward_in,
            feed_forward_out,
        ),
    )
