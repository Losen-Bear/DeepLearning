import numpy as np

from course_support.gradcheck import check_gradients
from minidl.components.g14_lstm import LSTMCell


def test_known_gate_outputs():
    op = LSTMCell()
    (h, c), cache = op.forward(
        (
            np.zeros((1, 2)),
            np.zeros((1, 1)),
            np.array([[2.0]]),
            np.zeros((2, 4)),
            np.zeros((1, 4)),
            np.zeros(4),
        ),
        attrs={},
    )
    np.testing.assert_allclose(c, [[1.0]])
    np.testing.assert_allclose(h, [[0.5 * np.tanh(1)]])
    dx, dh, dc, *_ = op.backward(cache, (np.zeros_like(h), np.ones_like(c)))
    np.testing.assert_allclose(dc, [[0.5]])
    np.testing.assert_allclose(dx, 0)
    np.testing.assert_allclose(dh, 0)


def test_all_lstm_inputs_receive_correct_two_output_gradients():
    op = LSTMCell()
    rng = np.random.default_rng(19)
    shapes = ((2, 3), (2, 2), (2, 2), (3, 8), (2, 8), (8,))
    values = tuple(rng.normal(0, 0.4, shape) for shape in shapes)
    dh, dc = rng.normal(size=(2, 2)), rng.normal(size=(2, 2))
    errors = check_gradients(op, values, (dh, dc))
    assert len(errors) == 6
    # A hidden-state-only check would miss a backward rule that drops dc.
    zero = np.zeros_like(dh)
    _, cache = op.forward(values, attrs={})
    assert np.linalg.norm(op.backward(cache, (zero, dc))[2]) > 0


def test_saturated_gates_are_finite_and_can_preserve_memory():
    x, h, c = np.zeros((1, 1)), np.zeros((1, 1)), np.array([[2.0]])
    inputs = (
        x,
        h,
        c,
        np.zeros((1, 4)),
        np.zeros((1, 4)),
        np.array([-1000.0, 1000.0, 20.0, 1000.0]),
    )
    op = LSTMCell()
    with np.errstate(over="raise", invalid="raise"):
        (new_h, new_c), cache = op.forward(inputs, attrs={})
    np.testing.assert_allclose(new_c, c)
    np.testing.assert_allclose(new_h, np.tanh(c))
    assert all(
        np.isfinite(g).all()
        for g in op.backward(cache, (np.ones_like(h), np.ones_like(c)))
    )


def test_single_cell_retains_context_for_both_calls():
    op = LSTMCell()
    args = (
        np.zeros((1, 1)),
        np.zeros((1, 1)),
        np.array([[2.0]]),
        np.zeros((1, 4)),
        np.zeros((1, 4)),
        np.zeros(4),
    )
    _, first_cache = op.forward(args, attrs={})
    modified = (*args[:-1], np.array([0.0, -2.0, 0.0, 0.0]))
    _, second_cache = op.forward(modified, attrs={})
    seed = (np.zeros((1, 1)), np.ones((1, 1)))
    assert op.backward(first_cache, seed)[2].item() == 0.5
    np.testing.assert_allclose(
        op.backward(second_cache, seed)[2], [[1 / (1 + np.exp(2))]]
    )

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
from course_support.gradcheck import check_gradients
from minidl.components.g14_lstm.sequence import LSTMSequence


def test_sequence_zero_weights_and_both_final_states():
    xs = np.zeros((1, 3, 1))
    values = (
        xs,
        np.zeros((1, 1)),
        np.array([[2.0]]),
        np.zeros((1, 4)),
        np.zeros((1, 4)),
        np.zeros(4),
    )
    op = LSTMSequence()
    (ys, h, c), _ = op.forward(values, attrs={})
    np.testing.assert_allclose(ys, 0.5 * np.tanh(np.array([[[1.0], [0.5], [0.25]]])))
    np.testing.assert_allclose(h, ys[:, -1])
    np.testing.assert_allclose(c, [[0.25]])


def test_sequence_bptt_all_parameters_and_initial_states():
    rng = np.random.default_rng(114)
    values = tuple(
        rng.normal(0, 0.3, s) for s in [(1, 3, 2), (1, 2), (1, 2), (2, 8), (2, 8), (8,)]
    )
    seeds = (
        rng.normal(size=(1, 3, 2)),
        rng.normal(size=(1, 2)),
        rng.normal(size=(1, 2)),
    )
    check_gradients(LSTMSequence(), values, seeds)
