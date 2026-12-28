"""G20 模型参数与持久缓冲区快照。"""

import numpy as np
from .atomic import atomic_save_arrays, read_arrays


def _targets(model):
    """收集模型去重后的参数/缓冲目标。

    参数 model：提供 named_parameters()/named_buffers() 的模型。
    返回名称→底层数组（参数用 .data，缓冲已是 ndarray）的字典；
    按对象身份去重共享对象；参数与缓冲名称冲突时抛 ValueError。
    """
    # TODO(G20)
    targets = {}
    seen = set()
    for name, parameter in model.named_parameters():
        name = str(name)
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        if name in targets:
            raise ValueError(f"Duplicate target name: {name}")
        targets[name] = np.asarray(getattr(parameter, "data", parameter))
    for name, buffer in model.named_buffers():
        name = str(name)
        if id(buffer) in seen:
            continue
        seen.add(id(buffer))
        if name in targets:
            raise ValueError(f"Name conflict between parameter and buffer: {name}")
        targets[name] = np.asarray(buffer)
    return targets


def state_dict(model):
    """返回不与模型共享数组的状态快照。

    参数 model：目标模型。返回名称→独立 ndarray 副本的字典（基于 _targets），
    不能与 _targets 返回的底层可变数组共享所有权。
    """
    # TODO(G20)
    return {name: np.array(array, copy=True) for name, array in _targets(model).items()}


def save_weights(model, path):
    """将完整模型状态交给版本化保存入口。

    参数 model：目标模型；path：存档路径。
    收集参数和持久缓冲的完整状态并调用 atomic_save_arrays 写入；
    具有文件副作用，不把结果包装为 Tensor、不返回局部 cache。
    """
    # TODO(G20)
    atomic_save_arrays(path, _targets(model))


def load_weights(model, path, strict=True):
    """从存档加载权重：先整体校验再原地写入。

    参数 model：目标模型；path：存档路径；strict：严格模式（默认 True）要求
    存档键集合与目标完全一致，非严格模式只加载交集。
    所有待加载数组的 shape 和 dtype 必须与目标一致，否则报错；
    先验证全部更新，再原地写入模型数组（保持参数对象身份与模型连接），
    失败时不允许只更新一部分。
    返回 {'missing': [...], 'unexpected': [...]} 两个排序列表（严格模式下为空）。
    """
    # TODO(G20)
    archive = read_arrays(path)
    targets = _targets(model)
    missing = sorted(set(targets) - set(archive))
    unexpected = sorted(set(archive) - set(targets))
    if strict and (missing or unexpected):
        raise ValueError("Checkpoint keys do not match the model")
    updates = []
    for name in sorted(set(targets) & set(archive)):
        target = targets[name]
        value = archive[name]
        if target.shape != value.shape:
            raise ValueError(f"Shape mismatch for {name}: {target.shape} != {value.shape}")
        if target.dtype != value.dtype:
            raise ValueError(f"Dtype mismatch for {name}: {target.dtype} != {value.dtype}")
        updates.append((target, value))
    for target, value in updates:
        target[...] = value
    return {"missing": missing, "unexpected": unexpected}
