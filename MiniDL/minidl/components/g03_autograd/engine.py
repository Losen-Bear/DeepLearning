"""G03 多输出算子的反向模式自动微分引擎。"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
import numpy as np
from ...contracts import Operator
from ..g01_tensor.tensor import Tensor

_grad_enabled = ContextVar("minidl_grad_enabled", default=True)


@contextmanager
def no_grad():
    token = _grad_enabled.set(False)
    try:
        yield
    finally:
        _grad_enabled.reset(token)


@dataclass(eq=False)
class _Call:
    op: Operator
    inputs: tuple[Tensor, ...]
    cache: Any
    outputs: tuple[tuple[tuple[int, ...], np.dtype], ...]


def apply(op: Operator, *inputs, **attrs) -> tuple[Tensor, ...]:
    """执行局部算子并创建相互对应的 Tensor 输出与图节点。

    参数 op：局部算子；*inputs：Tensor 或普通数组（内部转为 Tensor）；**attrs：算子属性。
    调用 op.forward(inputs 数组元组, attrs)，始终返回非空 Tensor 元组；
    算子未返回非空元组时抛 TypeError。仅在梯度开启且有输入请求梯度时记录 _Call 节点
    （op、输入、cache、各输出 shape/dtype）；非浮点输出不跟踪；no_grad 下不建节点。
    返回形式：return (y1, y2)   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G03)
    tensors = tuple(value if isinstance(value, Tensor) else Tensor(value) for value in inputs)
    arrays = tuple(tensor.data for tensor in tensors)
    result = op.forward(arrays, attrs=attrs)
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError("op.forward must return (outputs, cache)")
    raw_outputs, cache = result
    if not isinstance(raw_outputs, tuple) or len(raw_outputs) == 0:
        raise TypeError("op.forward must return a non-empty tuple of outputs")

    tracked = _grad_enabled.get() and any(tensor.requires_grad for tensor in tensors)
    arrays_output = tuple(np.asarray(output) for output in raw_outputs)
    node = None
    if tracked:
        node = _Call(
            op=op,
            inputs=tensors,
            cache=cache,
            outputs=tuple((array.shape, array.dtype) for array in arrays_output),
        )

    outputs = []
    for slot, array in enumerate(arrays_output):
        tracks_slot = node is not None and array.dtype.kind == "f"
        tensor = Tensor(array, requires_grad=tracks_slot)
        if tracks_slot:
            tensor._node = node
            tensor._slot = slot
        outputs.append(tensor)
    return tuple(outputs)


def _reverse_order(root):
    """生成去重的反向节点遍历顺序。

    参数 root：apply 记录的 _Call 调用节点（无节点时为 None），不接收 Tensor。
    返回从输出向输入的节点序列；共享节点只出现一次，
    但其所有输出分支的贡献需先汇总再传播。
    返回形式：return (call1, call2)   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G03)
    if root is None:
        return ()
    postorder = []
    visited = set()
    stack = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            postorder.append(node)
            continue
        key = id(node)
        if key in visited:
            continue
        visited.add(key)
        stack.append((node, True))
        for tensor in reversed(node.inputs):
            parent = getattr(tensor, "_node", None)
            if parent is not None and id(parent) not in visited:
                stack.append((parent, False))
    postorder.reverse()
    return tuple(postorder)


def backward(output: Tensor, seed=None):
    """从输出张量反向计算链式梯度并累加到叶子。

    参数 output：跟踪梯度的输出 Tensor；seed：上游梯度，标量默认为 1，
    非标量必须显式给出同形状 seed。output 不合法或种子形状不匹配时抛 ValueError。
    按 _reverse_order 逆序传播：向各节点 backward 传与输出槽位一一对应的梯度元组
    （未使用的浮点输出槽位补同形状零梯度），只向请求梯度的浮点输入传播；
    叶子梯度累加到 .grad，中间结果每次重新计算，不重复累计。
    """
    # TODO(G03)
    if not isinstance(output, Tensor) or not output.requires_grad:
        raise ValueError("backward expects a tensor that requires gradients")
    data = output.data
    if seed is None:
        if np.size(data) != 1:
            raise ValueError("a non-scalar output requires an explicit seed")
        seed_array = np.ones(np.shape(data), dtype=data.dtype if data.dtype.kind == "f" else np.float64)
    else:
        dtype = data.dtype if data.dtype.kind == "f" else np.float64
        seed_array = np.array(seed, dtype=dtype, copy=True)
        if seed_array.shape != np.shape(data):
            raise ValueError("seed shape does not match the output shape")

    root = output._node
    if root is None:
        if output._slot is not None:
            raise ValueError("tensor has a slot but no graph node")
        _accumulate(output, seed_array)
        return

    pending = {(id(root), output._slot): seed_array}
    for call in _reverse_order(root):
        output_grads = []
        for slot, (shape, dtype) in enumerate(call.outputs):
            key = (id(call), slot)
            if key in pending:
                output_grads.append(pending.pop(key))
            else:
                output_grads.append(np.zeros(shape, dtype=dtype))

        input_grads = call.op.backward(call.cache, tuple(output_grads))
        if input_grads is None or len(input_grads) != len(call.inputs):
            raise ValueError("op.backward must return one gradient per input")

        for tensor, gradient in zip(call.inputs, input_grads):
            if gradient is None or not tensor.requires_grad:
                continue
            if tensor.dtype.kind != "f":
                continue
            gradient = np.asarray(gradient)
            if gradient.shape != tensor.shape:
                raise ValueError("gradient shape does not match the input shape")
            if tensor._node is None:
                _accumulate(tensor, gradient)
            else:
                key = (id(tensor._node), tensor._slot)
                if key in pending:
                    pending[key] = pending[key] + gradient
                else:
                    pending[key] = np.array(gradient, copy=True)


def _accumulate(tensor, gradient):
    if tensor.grad is None:
        tensor.grad = np.array(gradient, copy=True)
    else:
        tensor.grad = tensor.grad + gradient
