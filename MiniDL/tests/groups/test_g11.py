import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g11_regularization.batch_norm import BatchNorm1d
from minidl.components.g11_regularization.dropout import Dropout


class ReplayRandom:
    def __init__(self, *samples):
        self.samples = iter(samples)

    def random(self, size):
        return np.asarray(next(self.samples)).reshape(size)


def test_dropout_inverted_scaling_and_each_call_has_own_mask():
    rng = ReplayRandom([0.1, 0.9, 0.8, 0.3], [0.9, 0.1, 0.2, 0.7])
    op = Dropout(0.5, rng)
    x = np.ones((2, 2))
    (first,), a = op.forward((x,), attrs={"training": True})
    (second,), b = op.forward((x,), attrs={"training": True})
    np.testing.assert_array_equal(first, [[0, 2], [2, 0]])
    np.testing.assert_array_equal(second, [[2, 0], [0, 2]])
    seed = np.arange(1.0, 5.0).reshape(2, 2)
    np.testing.assert_array_equal(op.backward(a, (seed,))[0], first * seed)
    np.testing.assert_array_equal(op.backward(b, (seed,))[0], second * seed)


@pytest.mark.parametrize("training", [True, False])
def test_dropout_probability_zero_is_identity(training):
    op = Dropout(0, np.random.default_rng(3))
    x = np.array([1.0, -4.0])
    (out,), cache = op.forward((x,), attrs={"training": training})
    np.testing.assert_array_equal(out, x)
    np.testing.assert_array_equal(op.backward(cache, (x,))[0], x)


def test_dropout_eval_does_not_consume_rng():
    op = Dropout(0.9, ReplayRandom())
    x = np.array([-1.0, 3.0])
    (out,), _ = op.forward((x,), attrs={"training": False})
    np.testing.assert_array_equal(out, x)


def test_batchnorm_two_training_batches_then_eval_without_state_change():
    op = BatchNorm1d(1, eps=1e-5, momentum=0.5)
    gamma, beta = np.array([1.0]), np.array([0.0])
    for x, mean, var in [
        (np.array([[0.0], [4.0]]), 2, 4),
        (np.array([[4.0], [6.0]]), 5, 1),
    ]:
        (y,), _ = op.forward((x, gamma, beta), attrs={"training": True})
        np.testing.assert_allclose(y, (x - mean) / np.sqrt(var + 1e-5))
    # 初始 running 均值 0、方差 1；两次更新后均值 3、方差 1.75。
    x = np.array([[13.0], [11.0]])
    (first,), _ = op.forward((x, gamma, beta), attrs={"training": False})
    (second,), _ = op.forward((x, gamma, beta), attrs={"training": False})
    np.testing.assert_allclose(first, (x - 3) / np.sqrt(1.75 + 1e-5))
    np.testing.assert_array_equal(second, first)


def test_batchnorm_training_gradients_and_constant_inputs():
    op = BatchNorm1d(2, eps=1e-4, momentum=0.0)
    x = np.array([[1.0, 0.5], [2.0, 0.5], [4.0, 0.5]])
    inputs = (x, np.array([1.2, 0.3]), np.array([0.4, -0.2]))
    check_gradients(
        op,
        inputs,
        (np.array([[1.0, -2.0], [0.5, 1.0], [-1.0, 0.1]]),),
        attrs={"training": True},
    )

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
from course_support.gradcheck import check_gradients
from minidl.components.g11_regularization.batch_norm2d import BatchNorm2d


def test_bn2d_channel_statistics_and_eval_buffers():
    op = BatchNorm2d(2, momentum=1.0)
    x = np.arange(16.0).reshape(2, 2, 2, 2)
    gamma, beta = np.array([2.0, 0.5]), np.array([0.1, -0.3])
    mean = x.mean(axis=(0, 2, 3), keepdims=True)
    var = x.var(axis=(0, 2, 3), keepdims=True)
    (out,), _ = op.forward((x, gamma, beta), attrs={"training": True})
    expected = (x - mean) / np.sqrt(var + 1e-5) * gamma[None, :, None, None] + beta[
        None, :, None, None
    ]
    np.testing.assert_allclose(out, expected)
    (pred,), _ = op.forward((x + 10, gamma, beta), attrs={"training": False})
    np.testing.assert_allclose(
        pred, expected + 10 / np.sqrt(var + 1e-5) * gamma[None, :, None, None]
    )


def test_bn2d_all_input_gradients():
    rng = np.random.default_rng(111)
    inputs = (
        rng.normal(size=(2, 2, 2, 2)),
        np.array([0.7, 1.1]),
        np.array([0.2, -0.1]),
    )
    op = BatchNorm2d(2, momentum=0.0)
    check_gradients(
        op, inputs, (rng.normal(size=inputs[0].shape),), attrs={"training": True}
    )
