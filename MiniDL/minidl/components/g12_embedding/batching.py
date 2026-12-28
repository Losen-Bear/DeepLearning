"""G12 按长度生成掩码并填充整数序列。"""

import numpy as np


def pad_batch(sequences, pad_id):
    """把变长整数序列补齐到批内最大长度。

    参数 sequences：整数序列列表（原序列内部可以出现 pad_id）；pad_id：填充编号。
    返回 (ids, lengths, blocked)：ids 为 int64 (B,T)；lengths 为 (B,) 真实长度；
    blocked 为 bool (B,T)，True 表示补齐位置。掩码必须由原序列长度生成，
    不得通过值是否等于 pad_id 推测；空批与空序列也返回一致尺寸。
    """
    # TODO(G12)
    sequences = list(sequences)
    lengths = np.array([len(sequence) for sequence in sequences], dtype=np.int64)
    max_len = int(lengths.max()) if lengths.size else 0
    ids = np.full((len(sequences), max_len), pad_id, dtype=np.int64)
    for row, sequence in enumerate(sequences):
        if len(sequence):
            ids[row, : len(sequence)] = np.asarray(sequence, dtype=np.int64)
    blocked = np.arange(max_len)[None, :] >= lengths[:, None]
    return ids, lengths, blocked
