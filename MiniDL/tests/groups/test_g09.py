import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g09_pool.pooling import Flatten, Pool2d


@pytest.mark.parametrize(("kind", "expected"), [("max", -2), ("avg", -3.5)])
def test_pooling_negative_window(kind, expected):
    x = np.array([[[[-5.0, -2.0], [-4.0, -3.0]]]])
    (y,), _ = Pool2d(kind).forward((x,), attrs={})
    np.testing.assert_allclose(y, [[[[expected]]]])


def test_max_tie_uses_first_element_in_row_order():
    op = Pool2d("max")
    x = np.array([[[[0.0, 5.0], [5.0, 1.0]]]])
    _, cache = op.forward((x,), attrs={})
    (dx,) = op.backward(cache, (np.array([[[[3.0]]]]),))
    np.testing.assert_array_equal(dx, [[[[0, 3], [0, 0]]]])


@pytest.mark.parametrize("kind", ["max", "avg"])
def test_odd_edges_are_dropped_and_have_zero_gradient(kind):
    x = np.arange(30.0).reshape(1, 2, 3, 5)
    op = Pool2d(kind)
    (out,), cache = op.forward((x,), attrs={})
    assert out.shape == (1, 2, 1, 2)
    (dx,) = op.backward(cache, (np.ones_like(out),))
    np.testing.assert_array_equal(dx[:, :, -1, :], 0)
    np.testing.assert_array_equal(dx[:, :, :, -1], 0)
    check_gradients(op, (x,), (np.arange(out.size).reshape(out.shape),))


def test_flatten_preserves_batch_order_and_undoes_shape_in_backward():
    x = np.arange(24.0).reshape(2, 3, 2, 2)
    op = Flatten()
    (out,), cache = op.forward((x,), attrs={})
    np.testing.assert_array_equal(out, [np.arange(12), np.arange(12, 24)])
    seed = np.arange(24.0).reshape(2, 12) - 4
    (dx,) = op.backward(cache, (seed,))
    np.testing.assert_array_equal(dx, seed.reshape(x.shape))

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
from course_support.gradcheck import check_gradients
from minidl.components.g09_pool.general_pool import GeneralPool2d


def test_overlapping_average_windows_accumulate():
    op = GeneralPool2d("avg", (2, 2), (1, 1))
    x = np.arange(9.0).reshape(1, 1, 3, 3)
    (y,), cache = op.forward((x,), attrs={})
    np.testing.assert_array_equal(y, [[[[2, 3], [5, 6]]]])
    np.testing.assert_array_equal(
        op.backward(cache, (np.ones_like(y),))[0],
        [[[[0.25, 0.5, 0.25], [0.5, 1, 0.5], [0.25, 0.5, 0.25]]]],
    )


def test_rectangular_maxpool_gradients():
    op = GeneralPool2d("max", (2, 3), (1, 2))
    x = np.arange(20.0).reshape(1, 1, 4, 5)
    (y,), _ = op.forward((x,), attrs={})
    assert y.shape == (1, 1, 3, 2)
    check_gradients(op, (x,), (np.arange(6.0).reshape(y.shape),))
