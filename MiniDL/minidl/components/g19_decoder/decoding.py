"""G19 批量解码：温度采样与 EOS 处理。"""

import numpy as np


def _as_array(result):
    if isinstance(result, np.ndarray):
        return result
    data = getattr(result, "data", None)
    if data is not None:
        return np.asarray(data)
    return np.asarray(result)


def _sample_token(scores, temperature, rng):
    values = np.asarray(scores, dtype=float)
    shifted = (values - np.max(values)) / temperature
    probabilities = np.exp(shifted)
    probabilities = probabilities / np.sum(probabilities)
    draw = float(rng.random())
    index = int(np.searchsorted(np.cumsum(probabilities), draw, side="left"))
    return min(index, probabilities.shape[0] - 1)


def batch_generate(
    model, prefixes, steps, *, eos_id, pad_id, temperature=0.0, rng=None
):
    """执行逐样本 EOS 终止的批量贪心或温度采样生成。

    参数 model：接收 ids 返回 (B,T,V) 数组或 Tensor 的模型；prefixes：非空二维整数数组；
    steps：生成步数；keyword-only：eos_id 结束编号、pad_id 补齐编号、
    temperature 默认 0.0（0 为贪心，>0 按稳定 softmax 采样，负值/非有限抛 ValueError）、
    rng 指定时可复现。非法输入抛 ValueError。
    返回 (tokens, lengths)：tokens 为二维补齐序列，lengths 包括原始前缀与有效新 token
    （第一次生成的 EOS 计入长度，不含结束后补齐）。每个样本独立结束；
    前缀末位为 EOS 的样本从一开始即结束；结束样本后续补 pad_id、长度不再增长；
    全部结束时停止；steps=0 返回原前缀副本及其长度；不修改调用方前缀。
    """
    # TODO(G19)
    start = np.asarray(prefixes)
    if (
        start.ndim != 2
        or start.shape[0] < 1
        or start.shape[1] < 1
        or not np.issubdtype(start.dtype, np.integer)
    ):
        raise ValueError("prefixes must be a non-empty 2D integer array")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError("steps must be a non-negative integer")
    if steps < 0:
        raise ValueError("steps must be a non-negative integer")
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        raise ValueError("temperature must be a finite non-negative number")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be a finite non-negative number")
    if isinstance(eos_id, bool) or not isinstance(eos_id, (int, np.integer)):
        raise ValueError("eos_id must be an integer")
    if isinstance(pad_id, bool) or not isinstance(pad_id, (int, np.integer)):
        raise ValueError("pad_id must be an integer")
    eos = int(eos_id)
    pad = int(pad_id)
    source = np.random.default_rng() if rng is None else rng

    batch, prefix_length = start.shape
    horizon = int(steps)
    tokens = np.full((batch, prefix_length + horizon), pad, dtype=start.dtype)
    tokens[:, :prefix_length] = start
    lengths = np.full(batch, prefix_length, dtype=int)
    finished = tokens[:, prefix_length - 1] == eos

    for _ in range(horizon):
        if bool(np.all(finished)):
            break
        width = int(np.max(lengths))
        logits = _as_array(model(tokens[:, :width]))
        for row in range(batch):
            if finished[row]:
                continue
            scores = logits[row, int(lengths[row]) - 1]
            if temperature == 0.0:
                next_id = int(np.argmax(scores))
            else:
                next_id = _sample_token(scores, temperature, source)
            tokens[row, lengths[row]] = next_id
            lengths[row] += 1
            if next_id == eos:
                finished[row] = True

    visible = int(np.max(lengths))
    return tokens[:, :visible].copy(), lengths
