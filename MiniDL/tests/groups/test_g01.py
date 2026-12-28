import numpy as np
import pytest

from minidl.components.g01_tensor.tensor import Tensor


@pytest.mark.parametrize(
    "data", [np.array(2.0), np.ones((2, 3), dtype=np.float32), np.empty((0, 3))]
)
def test_data_shape_ndim_and_dtype(data):
    tensor = Tensor(data)
    assert tensor.shape == data.shape
    assert tensor.ndim == data.ndim
    assert tensor.dtype == data.dtype
    np.testing.assert_array_equal(tensor.data, data)
    assert not tensor.requires_grad
    assert tensor.grad is None


def test_owns_a_copy_of_external_array():
    source = np.array([1.0, 2.0])
    tensor = Tensor(source)
    source[0] = 99
    tensor.data[1] = 8
    np.testing.assert_array_equal(tensor.data, [1, 8])
    np.testing.assert_array_equal(source, [99, 2])


@pytest.mark.parametrize("data", [np.array([1, 2]), np.array([True, False])])
def test_non_float_can_store_but_cannot_track_gradient(data):
    assert Tensor(data).dtype == data.dtype
    with pytest.raises((ValueError, TypeError)):
        Tensor(data, requires_grad=True)


def test_zero_grad_preserves_data_and_tracking():
    tensor = Tensor([3.0, -2.0], requires_grad=True)
    tensor.grad = np.array([5.0, 6.0])
    tensor.zero_grad()
    tensor.zero_grad()
    assert tensor.grad is None
    assert tensor.requires_grad
    np.testing.assert_array_equal(tensor.data, [3, -2])

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
from minidl.components.g01_tensor.tensor import Tensor
from minidl.components.g01_tensor.ownership import (
    clone_tensor,
    detach_tensor,
    astype_tensor,
)


def test_clone_owns_data_and_discards_existing_gradient():
    original = Tensor(np.array([2.0, 3.0]), requires_grad=True)
    original.grad = np.ones(2)
    cloned = clone_tensor(original)
    assert cloned.requires_grad and cloned.grad is None
    cloned.data[0] = 8
    np.testing.assert_array_equal(original.data, [2, 3])


def test_detach_shares_storage_but_not_tracking():
    original = Tensor(np.array([2.0, 3.0]), requires_grad=True)
    detached = detach_tensor(original)
    assert not detached.requires_grad and detached.grad is None
    detached.data[0] = 9
    assert original.data[0] == 9 and original.requires_grad


def test_integer_conversion_closes_gradient_path():
    original = Tensor(np.array([2.8, -1.2]), requires_grad=True)
    result = astype_tensor(original, np.int64)
    np.testing.assert_array_equal(result.data, [2, -1])
    assert result.dtype == np.int64 and not result.requires_grad
