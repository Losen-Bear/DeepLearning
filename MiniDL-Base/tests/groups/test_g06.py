import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g06_losses.activations import Activation
from minidl.components.g06_losses.losses import CrossEntropy, MSE


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("relu", [0.0, 0.0, 2.0]),
        ("sigmoid", [0.119202922, 0.5, 0.880797078]),
        ("tanh", [-0.96402758, 0.0, 0.96402758]),
    ],
)
def test_pointwise_forward_known_values(kind, expected):
    (y,), _ = Activation(kind).forward((np.array([-2.0, 0.0, 2.0]),), attrs={})
    np.testing.assert_allclose(y, expected, atol=1e-8)


@pytest.mark.parametrize("kind", ["relu", "sigmoid", "tanh", "softmax"])
def test_activation_gradient_uses_nonuniform_upstream(kind):
    x = np.array([[-0.8, 0.3, 0.2], [0.4, -0.2, -0.7]])
    seed = np.array([[0.5, -2.0, 0.3], [-0.1, 1.0, 2.0]])
    check_gradients(Activation(kind), (x,), (seed,))


def test_relu_zero_derivative_convention():
    op = Activation("relu")
    _, cache = op.forward((np.array([-1.0, 0.0, 2.0]),), attrs={})
    (dx,) = op.backward(cache, (np.array([2.0, 3.0, 4.0]),))
    np.testing.assert_array_equal(dx, [0, 0, 4])


def test_softmax_is_stable_and_normalizes_selected_axis():
    x = np.array([[1000.0, 999.0], [999.0, 1000.0]])
    (y,), _ = Activation("softmax").forward((x,), attrs={"axis": 0})
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y.sum(axis=0), [1, 1])
    np.testing.assert_allclose(y[0], [0.731058579, 0.268941421])


def test_mse_value_and_both_gradients():
    op = MSE()
    inputs = (np.array([1.0, 3.0]), np.array([2.0, 1.0]))
    (loss,), _ = op.forward(inputs, attrs={})
    assert loss == pytest.approx(2.5)
    check_gradients(op, inputs, (np.array(0.7),))


def test_cross_entropy_stable_and_invariant_to_row_shifts():
    op = CrossEntropy()
    labels = np.array([1, 0])
    x = np.array([[1000.0, -1000.0], [-1000.0, 1000.0]])
    (loss,), cache = op.forward((x, labels), attrs={})
    (shifted,), _ = op.forward((x + np.array([[500.0], [-600.0]]), labels), attrs={})
    assert loss == pytest.approx(2000.0)
    assert shifted == pytest.approx(float(loss))
    dx, dlabels = op.backward(cache, (np.array(2.0),))
    assert dlabels is None
    np.testing.assert_allclose(dx, [[1, -1], [-1, 1]])


def test_cross_entropy_gradient_at_nonsaturated_logits():
    x, labels = np.array([[0.3, -0.2, 0.1], [0.6, 0.1, -0.4]]), np.array([2, 0])
    check_gradients(CrossEntropy(), (x, labels), (np.array(0.4),))

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from course_support.gradcheck import check_gradients
from minidl.components.g06_losses.classification import ConfigurableCrossEntropy


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_ignore_rows_and_reduction_gradient(reduction):
    x = np.array([[0.2, -0.4], [0.1, 0.7], [0.8, -0.2]])
    labels = np.array([0, -100, 1])
    op = ConfigurableCrossEntropy(reduction)
    (out,), cache = op.forward((x, labels), attrs={})
    expected = np.array([np.log1p(np.exp(-0.6)), 0, np.log1p(np.exp(1.0))])
    want = (
        expected
        if reduction == "none"
        else expected.sum() / (2 if reduction == "mean" else 1)
    )
    np.testing.assert_allclose(out, want)
    seed = np.array([0.3, 1.0, -0.2]) if reduction == "none" else np.array(0.7)
    dx, _ = op.backward(cache, (seed,))
    np.testing.assert_array_equal(dx[1], 0)
    check_gradients(op, (x, labels), (seed,))


def test_all_ignored_batch_has_zero_loss_and_gradient():
    op = ConfigurableCrossEntropy()
    (loss,), cache = op.forward((np.ones((2, 3)), np.array([-100, -100])), attrs={})
    assert loss == 0
    np.testing.assert_array_equal(
        op.backward(cache, (np.array(1.0),))[0], np.zeros((2, 3))
    )
