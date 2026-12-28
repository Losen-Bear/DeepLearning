"""G06 交叉熵：支持 ignore_index 与三种归约。"""

import numpy as np


class ConfigurableCrossEntropy:
    def __init__(self, reduction="mean", ignore_index=-100):
        """构造可配置交叉熵并校验参数。

        参数 reduction：'none'/'sum'/'mean'，默认 'mean'；ignore_index：忽略标签编号，默认 -100。
        归约名非法时抛 ValueError；保存配置供 forward/backward 使用。
        """
        # TODO(G06)
        if reduction not in {"none", "sum", "mean"}:
            raise ValueError(f"Unsupported reduction: {reduction!r}")
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, inputs, *, attrs):
        """计算带忽略标签的 softmax 交叉熵。

        参数 inputs=(logits, labels)：logits 为 (N,C) 浮点数组，labels 为 (N,) 整数数组，
        类别编号范围 [0,C)；attrs 恒为 {}。标签类型/形状非法或有效标签越界时抛 ValueError。
        返回 (outputs, cache)：outputs=(loss,)，reduction=none 时形状 (N,)，
        sum/mean 时为标量；忽略样本损失为零，mean 只除以有效样本数，
        全部被忽略时返回零损失；cache 记录 softmax 概率、有效掩码等信息。
        """
        # TODO(G06)
        logits = np.asarray(inputs[0], dtype=float)
        labels = np.asarray(inputs[1])
        if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] == 0:
            raise ValueError("logits must have shape (N,C)")
        count, classes = logits.shape
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("labels must be an integer array")
        if labels.ndim != 1 or labels.shape[0] != count:
            raise ValueError("labels must have shape (N,)")
        valid = labels != self.ignore_index
        if np.any(valid & ((labels < 0) | (labels >= classes))):
            raise ValueError("label out of range [0, C)")
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        total = np.sum(exp, axis=1, keepdims=True)
        probs = exp / total
        logsumexp = np.log(total[:, 0])
        safe_labels = np.where(valid, labels, 0)
        picked = shifted[np.arange(count), safe_labels]
        per_sample = np.where(valid, logsumexp - picked, 0.0)
        n_valid = int(np.count_nonzero(valid))
        if self.reduction == "none":
            loss = per_sample
        elif self.reduction == "sum":
            loss = np.float64(per_sample.sum())
        else:
            loss = np.float64(per_sample.sum() / n_valid) if n_valid else np.float64(0.0)
        cache = {
            "probs": probs,
            "labels": labels,
            "valid": valid,
            "n_valid": n_valid,
        }
        return (loss,), cache

    def backward(self, cache, output_grads):
        """ConfigurableCrossEntropy 的向量—雅可比积。

        参数 cache：forward 返回的缓存；output_grads：none 时为 (N,) 逐样本种子，
        sum/mean 时为标量种子，形状不符时报错。
        返回 (dlogits, None)：dlogits 形状 (N,C)，忽略样本梯度为零，
        全部被忽略时返回零梯度；labels 不参与求导，对应位置返回 None。
        """
        # TODO(G06)
        seed = np.asarray(output_grads[0], dtype=float)
        probs = cache["probs"]
        labels, valid = cache["labels"], cache["valid"]
        count = probs.shape[0]
        if self.reduction == "none":
            if seed.shape != (count,):
                raise ValueError("reduction='none' expects one seed per sample")
            factor = seed
        else:
            if seed.size != 1:
                raise ValueError("scalar reduction expects a scalar seed")
            factor = None
        delta = np.array(probs, copy=True)
        rows = np.arange(count)[valid]
        delta[rows, labels[valid]] -= 1.0
        delta[~valid] = 0.0
        if self.reduction == "none":
            delta *= factor[:, None]
        else:
            scale = float(seed.reshape(()))
            if self.reduction == "mean":
                scale = scale / cache["n_valid"] if cache["n_valid"] else 0.0
            delta *= scale
        return delta, None
