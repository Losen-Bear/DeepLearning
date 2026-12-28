import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g02_arithmetic.arithmetic import BinaryOp, sum_to_shape


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("add", [8, 5]),
        ("sub", [4, 3]),
        ("mul", [12, 4]),
        ("div", [3, 4]),
    ],
)
def test_forward_known_values(kind, expected):
    (out,), _ = BinaryOp(kind).forward(
        (np.array([6.0, 4.0]), np.array([2.0, 1.0])), attrs={}
    )
    np.testing.assert_allclose(out, expected)


@pytest.mark.parametrize("kind", ["add", "sub", "mul", "div"])
def test_gradients_with_two_different_broadcast_axes(kind):
    a = np.array([2.0, 3.0, 4.0, 5.0]).reshape(2, 1, 2)
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape(1, 3, 2)
    seed = np.linspace(-0.6, 0.4, 12).reshape(2, 3, 2)
    check_gradients(BinaryOp(kind), (a, b), (seed,))


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((), 24),
        ((3,), [8, 8, 8]),
        ((2, 1, 1), [[[12]], [[12]]]),
    ],
)
def test_sum_to_shape_preserves_singleton_axes(shape, expected):
    result = sum_to_shape(np.ones((2, 4, 3)), shape)
    assert np.shape(result) == shape
    np.testing.assert_array_equal(result, expected)

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from course_support.gradcheck import check_gradients
from minidl.components.g02_arithmetic.power import Power


def test_power_forward_and_broadcast_gradient_for_both_inputs():
    a, b = np.array([[2.0], [3.0]]), np.array([0.5, 2.0, -1.0])
    op = Power()
    (out,), _ = op.forward((a, b), attrs={})
    np.testing.assert_allclose(out, [[np.sqrt(2), 4, 0.5], [np.sqrt(3), 9, 1 / 3]])
    check_gradients(op, (a, b), (np.array([[1.0, -2.0, 0.5], [0.2, 1.0, -1.0]]),))


def test_nonpositive_base_is_rejected():
    with pytest.raises(ValueError):
        Power().forward((np.array([0.0, -1.0]), np.array([2.0])), attrs={})
