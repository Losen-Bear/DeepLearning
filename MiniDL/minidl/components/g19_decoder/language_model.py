"""G19 解码器语言模型：下一词标签与贪心生成。"""

import numpy as np
from numbers import Integral

from ...runtime.composition import Composed


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _as_array(result):
    if isinstance(result, np.ndarray):
        return result
    data = getattr(result, "data", None)
    if data is not None:
        return np.asarray(data)
    return np.asarray(result)


def make_lm_batch(tokens):
    """生成下一 token 预测的输入与标签（独立副本）。

    参数 tokens：整数 (B,T) 数组且 T>=2，不合法类型/形状抛 ValueError。
    返回 (inputs, targets)：分别为 tokens[:, :-1] 与 tokens[:, 1:] 的两个独立副本，
    修改其一不得影响另一者或原数组。
    """
    # TODO(G19)
    array = np.asarray(tokens)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError("tokens must be a 2D array with at least two time steps")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("tokens must contain integer ids")
    return array[:, :-1].copy(), array[:, 1:].copy()


def build_decoder(api, vocab_size, model_width, config):
    """组装 decoder-only 因果语言模型。

    参数 api：提供 embedding(V,D)、block(D,config)、linear(D,V) 工厂及 add、
    positions(T,D)、causal_mask(T) 图操作；vocab_size：词表大小 V；model_width：D；
    config：传给 block 的配置。
    返回 tokens→logits 的可调用模型：输入 (B,T)、输出 (B,T,V)；
    组装顺序为词嵌入、位置编码相加、带 causal mask 的 api.block、linear 分类头，
    参数层经公共 Composed 登记；前向保留 Tensor 图，不得把图中间量转为裸数组；
    不要求编码器交叉注意力。
    """
    # TODO(G19)
    vocab = _positive_int(vocab_size, "vocab_size")
    width = _positive_int(model_width, "model_width")

    embedding = api.embedding(vocab, width)
    block = api.block(width, config)
    classifier = api.linear(width, vocab)

    def run(tokens):
        if len(tokens.shape) != 2:
            raise ValueError("decoder input must have shape (B,T)")
        length = tokens.shape[1]
        hidden = embedding(tokens)
        hidden = api.add(hidden, api.positions(length, width))
        hidden = block(hidden, api.causal_mask(length))
        return classifier(hidden)

    return Composed(run, children=(embedding, block, classifier))


def generate(model, prefix, steps):
    """按最后位置最大分数贪心扩展一条前缀。

    参数 model：接收 ids 返回 logits 的模型；prefix：非空一维整数前缀；
    steps：非负步数，非法输入抛 ValueError。
    每步读取模型最后位置 logits 选 argmax；返回含前缀的一维完整序列，
    不修改调用方 prefix。
    """
    # TODO(G19)
    sequence = np.asarray(prefix)
    if (
        sequence.ndim != 1
        or sequence.size < 1
        or not np.issubdtype(sequence.dtype, np.integer)
    ):
        raise ValueError("prefix must be a non-empty 1D integer array")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError("steps must be a non-negative integer")
    if steps < 0:
        raise ValueError("steps must be a non-negative integer")

    generated = [int(value) for value in sequence.tolist()]
    for _ in range(int(steps)):
        batch = np.asarray([generated], dtype=sequence.dtype)
        logits = _as_array(model(batch))
        generated.append(int(np.argmax(logits[0, -1])))
    return np.asarray(generated, dtype=sequence.dtype)
