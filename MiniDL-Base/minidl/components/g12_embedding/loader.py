"""G12 可复现批索引与逆排列生成。"""

import numpy as np


def batch_indices(lengths, batch_size, *, seed=0, shuffle=True, bucket=True):
    """生成完整且可复现的分批原样本索引。

    参数 lengths：各样本长度序列；batch_size：正整数批大小；
    keyword-only：seed 默认 0（同 seed 可复现且不改变全局随机状态）、shuffle 默认 True、
    bucket 默认 True。bucket=True 时按长度升序稳定排序并按 batch_size 连续切分；
    shuffle=True 时打乱批次顺序（非分桶模式可打乱样本顺序）。
    返回 list[list[int]]：原样本索引的分批列表，不丢失、不重复样本。
    """
    # TODO(G12)
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool):
        raise ValueError("batch_size must be a positive integer")
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    lengths = np.asarray(lengths).reshape(-1)
    count = lengths.shape[0]
    if count == 0:
        return []

    rng = np.random.default_rng(seed)
    if bucket:
        order = np.argsort(lengths, kind="stable")
    else:
        order = np.arange(count)
        if shuffle:
            order = rng.permutation(count)

    batches = [
        [int(index) for index in order[start : start + batch_size]]
        for start in range(0, count, batch_size)
    ]
    if shuffle and bucket:
        batches = [batches[index] for index in rng.permutation(len(batches))]
    return batches


def restore_order(values, original_indices):
    """按完整原索引置换把 values 恢复为原始顺序。

    参数 values：按 original_indices 排列的数组；original_indices：完整置换索引，
    不是完整置换时抛 ValueError。
    返回 ndarray 独立副本（原始顺序），不创建计算图、不返回 cache。
    """
    # TODO(G12)
    values = np.asarray(values)
    indices = np.asarray(original_indices)
    count = values.shape[0]
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValueError("original_indices must be a 1-D integer permutation")
    if indices.shape[0] != count or not np.array_equal(np.sort(indices), np.arange(count)):
        raise ValueError("original_indices must be a complete permutation")
    restored = np.empty_like(values)
    restored[indices] = values
    return restored
