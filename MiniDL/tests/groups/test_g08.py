import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g08_conv.conv2d import Conv2dOp, conv2d


def test_asymmetric_kernel_orientation_and_bias():
    x = np.arange(1.0, 10.0).reshape(1, 1, 3, 3)
    w = np.zeros((1, 1, 3, 3))
    w[0, 0, 0, 1], w[0, 0, 2, 0] = 2, -3
    (y,), _ = Conv2dOp().forward((x, w, np.array([4.0])), attrs={})
    np.testing.assert_allclose(y, [[[[-13]]]])


def test_batches_and_input_output_channels_do_not_mix():
    x = np.empty((2, 2, 3, 4))
    x[0, 0], x[0, 1], x[1, 0], x[1, 1] = 1, 2, 3, 4
    w = np.ones((2, 2, 3, 3))
    w[1, 0], w[1, 1] = -1, 2
    (y,), _ = Conv2dOp().forward((x, w, np.array([1.0, -2.0])), attrs={})
    np.testing.assert_allclose(y, [[[[28, 28]], [[25, 25]]], [[[64, 64]], [[43, 43]]]])


def test_dx_accumulates_overlapping_windows_and_bias_sums_all_positions():
    op = Conv2dOp()
    x, w, b = np.ones((1, 1, 4, 4)), np.ones((1, 1, 3, 3)), np.zeros(1)
    _, cache = op.forward((x, w, b), attrs={})
    dx, dw, db = op.backward(cache, (np.ones((1, 1, 2, 2)),))
    np.testing.assert_array_equal(
        dx[0, 0], [[1, 2, 2, 1], [2, 4, 4, 2], [2, 4, 4, 2], [1, 2, 2, 1]]
    )
    np.testing.assert_array_equal(dw, np.full_like(w, 4))
    np.testing.assert_array_equal(db, [4])


def test_all_conv_inputs_pass_finite_differences():
    rng = np.random.default_rng(8)
    shapes = ((1, 2, 4, 4), (2, 2, 3, 3), (2,))
    inputs = tuple(rng.normal(size=shape) for shape in shapes)
    check_gradients(Conv2dOp(), inputs, (rng.normal(size=(1, 2, 2, 2)),))


def test_framework_wrapper_uses_same_operator_and_unwraps_output():
    sentinel = object()

    def apply_fn(op, *args, **attrs):
        assert isinstance(op, Conv2dOp)
        assert args == (1, 2, 3)
        return (sentinel,)

    assert conv2d(apply_fn, 1, 2, 3) is sentinel

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from course_support.gradcheck import check_gradients
from minidl.components.g08_conv.general_conv import GeneralConv2d


def test_stride_padding_and_rectangular_kernel_known_values():
    op = GeneralConv2d(stride=2, padding=1)
    x = np.arange(1.0, 10.0).reshape(1, 1, 3, 3)
    w = np.ones((1, 1, 2, 3))
    (y,), _ = op.forward((x, w, np.array([0.5])), attrs={})
    np.testing.assert_allclose(y, [[[[3.5, 5.5], [24.5, 28.5]]]])


def test_general_conv_gradients_with_strided_padding():
    rng = np.random.default_rng(108)
    inputs = tuple(rng.normal(size=s) for s in [(1, 2, 3, 3), (2, 2, 2, 3), (2,)])
    op = GeneralConv2d(stride=2, padding=1)
    (y,), _ = op.forward(inputs, attrs={})
    check_gradients(op, inputs, (rng.normal(size=y.shape),))


@pytest.mark.parametrize("kwargs", [{"stride": 0}, {"padding": -1}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        GeneralConv2d(**kwargs)
