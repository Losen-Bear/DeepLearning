import numpy as np
import pytest

from minidl import Tensor  # 公共骨架的兼容张量，G01 提交可以缺席。
from minidl.components.g03_autograd.engine import apply, backward


class Add:
    def forward(self, inputs, *, attrs):
        return (inputs[0] + inputs[1],), None

    def backward(self, cache, output_grads):
        return (output_grads[0],) * 2


class Square:
    def forward(self, inputs, *, attrs):
        return (inputs[0] ** 2,), inputs[0]

    def backward(self, cache, output_grads):
        return (2 * cache * output_grads[0],)


class TwoOutputs:
    def __init__(self):
        self.calls = 0

    def forward(self, inputs, *, attrs):
        (x,) = inputs
        return (2 * x, 5 * x), None

    def backward(self, cache, output_grads):
        self.calls += 1
        a, b = output_grads
        return (2 * a + 5 * b,)


def test_shared_leaf_accumulates_two_paths():
    x = Tensor(3.0, requires_grad=True)
    y = apply(Add(), apply(Square(), x)[0], x)[0]
    backward(y)
    np.testing.assert_allclose(x.grad, 7)


def test_shared_node_receives_two_contributions_before_backward():
    x = Tensor(3.0, requires_grad=True)
    middle = apply(Square(), x)[0]
    y = apply(Add(), middle, middle)[0]
    backward(y)
    np.testing.assert_allclose(x.grad, 12)


@pytest.mark.parametrize(
    ("slots", "expected"), [("first", 2), ("second", 5), ("both", 7)]
)
def test_multi_output_slots_and_single_backward_call(slots, expected):
    x = Tensor(1.0, requires_grad=True)
    op = TwoOutputs()
    a, b = apply(op, x)
    outputs = {"first": a, "second": b}
    backward(apply(Add(), a, b)[0] if slots == "both" else outputs[slots])
    assert op.calls == 1
    np.testing.assert_allclose(x.grad, expected)


def test_non_scalar_seed_and_repeated_backward():
    x = Tensor([2.0, 3.0], requires_grad=True)
    y = apply(Square(), x)[0]
    with pytest.raises((ValueError, TypeError)):
        backward(y)
    for _ in range(2):
        backward(y, seed=np.array([1.0, -2.0]))
    np.testing.assert_allclose(x.grad, [8, -24])


def test_constants_do_not_receive_gradients():
    a, b = Tensor(3.0, requires_grad=True), Tensor(4.0)
    backward(apply(Add(), a, b)[0])
    assert b.grad is None
    np.testing.assert_allclose(a.grad, 1)

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

from types import SimpleNamespace
import numpy as np
from minidl.components.g03_autograd.inspection import graph_summary


def leaf():
    return SimpleNamespace(_node=None, grad=np.array([3.0]))


def output(*parents):
    return SimpleNamespace(_node=SimpleNamespace(inputs=parents))


def test_graph_inspection_deduplicates_nodes_and_leaves():
    x, y = leaf(), leaf()
    a = output(x, y)
    root = output(a, a, x)
    assert graph_summary(root) == {"nodes": 2, "leaves": 2, "depth": 2}
    np.testing.assert_array_equal(x.grad, [3.0])


def test_iterative_graph_inspection_supports_deep_graph():
    x = leaf()
    for _ in range(1500):
        x = output(x)
    assert graph_summary(x) == {"nodes": 1500, "leaves": 1, "depth": 1500}
