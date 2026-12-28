"""G18 多头注意力组装，图路径不做数组转换。"""

from numbers import Integral

from ...runtime.composition import Composed


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def build_multihead(api, model_width, heads):
    """组装多头自注意力模型（拆头/合头经图接口完成）。

    参数 api：提供 linear 工厂与 reshape、transpose、attention 图操作；
    model_width：D>0，heads>0 且 D 能整除 heads，否则 ValueError。
    通过 api.linear 创建四个独立 D→D 投影（Q/K/V/输出），Q/K/V 拆为 (B,H,T,D/H)
    交给 api.attention，合头后做输出投影；返回接收 (x, blocked=None) 的可调用模型，
    x=(B,T,D)，输出 (B,T,D)。层经公共 Composed 登记，前向保持 Tensor 图，
    不得 np.asarray(x) 或取 x.data 做中间计算。
    """
    # TODO(G18)
    width = _positive_int(model_width, "model_width")
    head_count = _positive_int(heads, "heads")
    if width % head_count:
        raise ValueError("model_width must be divisible by heads")
    head_dim = width // head_count

    query_projection = api.linear(width, width)
    key_projection = api.linear(width, width)
    value_projection = api.linear(width, width)
    output_projection = api.linear(width, width)

    def split_heads(projected, batch, length):
        reshaped = api.reshape(
            projected, (batch, length, head_count, head_dim)
        )
        return api.transpose(reshaped, (0, 2, 1, 3))

    def run(x, blocked=None):
        if len(x.shape) != 3 or x.shape[-1] != width:
            raise ValueError(f"multihead input must have shape (B,T,{width})")
        batch, length = x.shape[0], x.shape[1]
        query = split_heads(query_projection(x), batch, length)
        key = split_heads(key_projection(x), batch, length)
        value = split_heads(value_projection(x), batch, length)
        attended = api.attention(query, key, value, blocked)
        merged = api.transpose(attended, (0, 2, 1, 3))
        merged = api.reshape(merged, (batch, length, width))
        return output_projection(merged)

    return Composed(
        run,
        children=(
            query_projection,
            key_projection,
            value_projection,
            output_projection,
        ),
    )
