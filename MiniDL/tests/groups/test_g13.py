import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g13_rnn.cell import RNNCell
from minidl.components.g13_rnn.scan import rnn_step_adapter, scan


def slice_time(xs, time):
    return xs[:, time, :]


def test_rnn_single_step_and_local_gradients():
    x, h = np.array([[0.3, -0.2]]), np.array([[0.5]])
    wx, wh, b = np.array([[0.4], [-0.8]]), np.array([[0.7]]), np.array([0.1])
    values = (x, h, wx, wh, b)
    op = RNNCell()
    (out,), _ = op.forward(values, attrs={})
    np.testing.assert_allclose(out, [[np.tanh(0.73)]])
    check_gradients(op, values, (np.array([[-0.6]]),))


@pytest.mark.parametrize("steps", [1, 4])
def test_scan_visits_all_steps_in_order(steps):
    xs = np.arange(2 * steps * 3.0).reshape(2, steps, 3)
    initial = np.ones((2, 3))

    def step(xt, h):
        new = xt + h
        return new, new

    out, final = scan(step, xs, initial, slice_time=slice_time, stack=np.stack)
    np.testing.assert_allclose(out, np.cumsum(xs, axis=1) + 1)
    np.testing.assert_allclose(final, out[:, -1])


def test_scan_passes_entire_tuple_state():
    xs = np.array([[[1.0], [2.0], [3.0]]])

    def step(xt, state):
        h, c = state
        new_c = c + xt
        new_h = h + 2 * new_c
        return new_h, (new_h, new_c)

    out, (h, c) = scan(
        step,
        xs,
        (np.zeros((1, 1)), np.ones((1, 1))),
        slice_time=slice_time,
        stack=np.stack,
    )
    np.testing.assert_array_equal(out, [[[4], [12], [26]]])
    np.testing.assert_array_equal(h, [[26]])
    np.testing.assert_array_equal(c, [[7]])


def test_rnn_adapter_reuses_single_output_as_state():
    def apply_fn(op, *args, **attrs):
        assert isinstance(op, RNNCell)
        assert args == ("x", "h", "wx", "wh", "b")
        return ("next",)

    assert rnn_step_adapter(apply_fn, ("wx", "wh", "b"))("x", "h") == ("next", "next")


def test_two_local_backward_steps_send_gradient_to_first_input():
    op = RNNCell()
    h0, wx, wh, b = (
        np.array([[0.25]]),
        np.array([[0.6]]),
        np.array([[0.8]]),
        np.array([0.1]),
    )

    def two_steps(x0, x1):
        (h1,), first = op.forward((x0, h0, wx, wh, b), attrs={})
        (h2,), second = op.forward((x1, h1, wx, wh, b), attrs={})
        return h2.item(), first, second

    x0, x1 = np.array([[0.4]]), np.array([[-0.2]])
    _, first, second = two_steps(x0, x1)
    _, dh1, *_ = op.backward(second, (np.ones((1, 1)),))
    dx0, *_ = op.backward(first, (dh1,))
    eps = 1e-6
    expected = (two_steps(x0 + eps, x1)[0] - two_steps(x0 - eps, x1)[0]) / (2 * eps)
    assert abs(expected) > 0.05
    np.testing.assert_allclose(dx0, [[expected]], atol=1e-7)

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

from types import SimpleNamespace
import numpy as np
from minidl.components.g13_rnn.masked_scan import masked_scan


def test_ended_sequences_keep_state_and_emit_zero():
    xs = np.array([[[1.0], [9.0], [9.0]], [[2.0], [3.0], [9.0]], [[5.0], [5.0], [5.0]]])
    api = SimpleNamespace(
        slice_time=lambda x, t: x[:, t], stack=np.stack, where=np.where
    )

    def step(x, state):
        h, c = state
        return h + x, (h + x, c + 2 * x)

    out, (h, c) = masked_scan(
        step, xs, (np.zeros((3, 1)), np.ones((3, 1))), np.array([1, 2, 0]), api=api
    )
    np.testing.assert_array_equal(
        out, [[[1], [0], [0]], [[2], [5], [0]], [[0], [0], [0]]]
    )
    np.testing.assert_array_equal(h, [[1], [5], [0]])
    np.testing.assert_array_equal(c, [[3], [11], [1]])
