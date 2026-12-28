import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g04_matrix.linear_algebra import Matmul2d, Reduction
from minidl.components.g04_matrix.shape_ops import (
    Join,
    Reshape,
    SliceTime,
    Split,
    Transpose,
)


def test_nonsquare_matmul_forward_and_two_gradients():
    a = np.array([[1.0, 2.0, 3.0], [4.0, -2.0, 0.0]])
    b = np.array([[2.0, 0.0], [-1.0, 3.0], [1.0, -2.0]])
    (out,), _ = Matmul2d().forward((a, b), attrs={})
    np.testing.assert_allclose(out, [[3, 0], [10, -6]])
    check_gradients(Matmul2d(), (a, b), (np.array([[1.0, 2.0], [-1.0, 0.5]]),))


@pytest.mark.parametrize("kind", ["sum", "mean"])
@pytest.mark.parametrize(("axis", "keepdims"), [(None, False), (-1, False), (0, True)])
def test_reduction_axes_and_gradients(kind, axis, keepdims):
    x = np.arange(6.0).reshape(2, 3)
    config = dict(axis=axis, keepdims=keepdims)
    expected = getattr(np, kind)(x, **config)
    op = Reduction(kind)
    (out,), _ = op.forward((x,), attrs=config)
    np.testing.assert_allclose(out, expected)
    seed = np.arange(expected.size, dtype=float).reshape(expected.shape) + 0.5
    check_gradients(op, (x,), (seed,), attrs=config)


@pytest.mark.parametrize(
    ("op", "attrs", "reference"),
    [
        (Reshape(), {"shape": (4, 6)}, lambda x: x.reshape(4, 6)),
        (Transpose(), {"axes": (2, 0, 1)}, lambda x: x.transpose(2, 0, 1)),
        (SliceTime(), {"time": 1}, lambda x: x[:, 1, :]),
    ],
)
def test_shape_op_routes_gradients_to_original_positions(op, attrs, reference):
    x = np.arange(24.0).reshape(2, 3, 4) / 10
    (out,), _ = op.forward((x,), attrs=attrs)
    np.testing.assert_array_equal(out, reference(x))
    seed = np.linspace(-0.5, 0.3, out.size).reshape(out.shape)
    check_gradients(op, (x,), (seed,), attrs=attrs)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("stack", [[[1, 2], [3, 4]]]),
        ("concat", [[1, 2, 3, 4]]),
    ],
)
def test_join_preserves_order_and_gradient_segments(kind, expected):
    a, b = np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]])
    op = Join(kind)
    (out,), _ = op.forward((a, b), attrs={"axis": 1})
    np.testing.assert_array_equal(out, expected)
    check_gradients(op, (a, b), (np.arange(4.0).reshape(out.shape),), attrs={"axis": 1})


def test_split_keeps_distinct_output_slots():
    x = np.arange(8.0).reshape(2, 4)
    op = Split()
    attrs = {"axis": 1, "sections": 2}
    (left, right), _ = op.forward((x,), attrs=attrs)
    np.testing.assert_array_equal(left, x[:, :2])
    np.testing.assert_array_equal(right, x[:, 2:])
    check_gradients(
        op, (x,), (np.zeros_like(left), np.arange(4.0).reshape(2, 2)), attrs=attrs
    )

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
from course_support.gradcheck import check_gradients
from minidl.components.g04_matrix.indexing import Gather


def test_repeated_gather_index_accumulates_gradient():
    x = np.arange(6.0).reshape(2, 3)
    ids = np.array([2, 0, 2])
    op = Gather()
    (out,), cache = op.forward((x, ids), attrs={"axis": -1})
    np.testing.assert_array_equal(out, [[2, 0, 2], [5, 3, 5]])
    seed = np.arange(1.0, 7.0).reshape(2, 3)
    dx, dids = op.backward(cache, (seed,))
    assert dids is None
    np.testing.assert_array_equal(dx, [[2, 0, 4], [5, 0, 10]])
    check_gradients(op, (x, ids), (seed,), attrs={"axis": -1})
