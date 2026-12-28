"""G20 版本化存档：原子替换与校验。"""

import os
from pathlib import Path
import tempfile
import numpy as np


_VERSION = "__minidl_version__"


def atomic_save_arrays(path, arrays, *, version=1):
    """写入版本化 NPZ 存档并原子替换目标文件。

    参数 path：目标文件路径（父目录应已存在）；arrays：名称→ndarray 字典，
    键须为非空字符串且不允许占用 __minidl_version__，拒绝 object 数组；
    keyword-only version：仅支持版本 1，其他值抛 ValueError；错误键抛 ValueError、
    object 数组抛 TypeError。
    存档为 NPZ 并加入 int64 标量版本字段；先写临时文件再原子替换目标，
    不直接在目标文件上逐步写；写入失败不得覆盖原有有效文件，临时文件最终清理。
    """
    # TODO(G20)
    if isinstance(version, (bool, np.bool_)) or not isinstance(version, (int, np.integer)) or int(version) != 1:
        raise ValueError("Only checkpoint version 1 is supported")
    payload = {}
    for name, value in arrays.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Checkpoint array names must be non-empty strings")
        if name == _VERSION:
            raise ValueError(f"Reserved checkpoint array name: {_VERSION}")
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"Object arrays cannot be saved: {name}")
        payload[name] = array
    payload[_VERSION] = np.array(1, dtype=np.int64)

    target = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(target))
    descriptor, temporary = tempfile.mkstemp(prefix=".minidl-save-", suffix=".npz", dir=parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, **payload)
        os.replace(temporary, target)
    except BaseException:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


def read_arrays(path):
    """安全读取 NPZ 存档并校验版本。

    参数 path：存档路径。以 allow_pickle=False 读取，校验标量版本为 1
    （不支持的版本抛 ValueError）。
    返回不含版本字段的独立数组字典（名称→ndarray 副本）。
    """
    # TODO(G20)
    with np.load(os.fspath(path), allow_pickle=False) as archive:
        if _VERSION not in archive.files:
            raise ValueError("Checkpoint is missing its version field")
        stored = np.asarray(archive[_VERSION])
        if stored.ndim != 0 or stored.dtype.kind not in "iu" or int(stored) != 1:
            raise ValueError("Unsupported checkpoint version")
        return {
            name: np.array(archive[name], copy=True)
            for name in archive.files
            if name != _VERSION
        }


def inspect_checkpoint(path):
    """返回存档的版本与各数组元信息，只读不改。

    参数 path：存档路径。
    返回 {'version': 1, 'arrays': {名称: {'shape': [...], 'dtype': '...'}}}；
    只报告元信息，不改变模型或文件。
    """
    # TODO(G20)
    with np.load(os.fspath(path), allow_pickle=False) as archive:
        if _VERSION not in archive.files:
            raise ValueError("Checkpoint is missing its version field")
        stored = np.asarray(archive[_VERSION])
        if stored.ndim != 0 or stored.dtype.kind not in "iu":
            raise ValueError("Checkpoint version must be an integer scalar")
        arrays = {}
        for name in archive.files:
            if name == _VERSION:
                continue
            array = archive[name]
            arrays[name] = {"shape": list(array.shape), "dtype": array.dtype.name}
        return {"version": int(stored), "arrays": arrays}
