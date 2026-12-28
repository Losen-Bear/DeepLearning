import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g15_gru.cell import (
    GRUCell,
    compare_parameter_counts,
    gru_step_adapter,
)


def scalar_inputs(update=0.0, reset=0.0, recurrent_candidate=0.8):
    return (
        np.array([[0.2]]),
        np.array([[0.75]]),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.array([0.0, update, 0.2]),
        np.array([reset, 0.0, recurrent_candidate]),
    )


def test_reset_is_applied_to_recurrent_candidate_bias():
    (out,), _ = GRUCell().forward(scalar_inputs(), attrs={})
    np.testing.assert_allclose(out, [[0.5 * np.tanh(0.2 + 0.5 * 0.8) + 0.5 * 0.75]])


@pytest.mark.parametrize(
    ("update", "expected"), [(1000.0, 0.75), (-1000.0, np.tanh(0.6))]
)
def test_update_gate_extremes(update, expected):
    with np.errstate(over="raise", invalid="raise"):
        (out,), _ = GRUCell().forward(scalar_inputs(update=update), attrs={})
    np.testing.assert_allclose(out, [[expected]], atol=1e-12)


def test_gru_all_input_gradients():
    rng = np.random.default_rng(15)
    shapes = ((2, 2), (2, 3), (2, 9), (3, 9), (9,), (9,))
    inputs = tuple(rng.normal(0, 0.3, shape) for shape in shapes)
    check_gradients(GRUCell(), inputs, (rng.normal(size=(2, 3)),))


def test_gru_scan_adapter_wires_state_and_parameters():
    def apply_fn(op, *inputs):
        assert isinstance(op, GRUCell)
        assert inputs == ("x", "h", "wx", "wh", "bx", "bh")
        return ("next",)

    step = gru_step_adapter(apply_fn, ("wx", "wh", "bx", "bh"))
    assert step("x", "h") == ("next", "next")


@pytest.mark.parametrize(("features", "hidden"), [(1, 2), (4, 3)])
def test_parameter_counts_under_documented_bias_convention(features, hidden):
    result = compare_parameter_counts({"input_dim": features, "hidden_dim": hidden})
    weights = (features + hidden) * hidden
    assert result == {
        "rnn": weights + hidden,
        "lstm": 4 * (weights + hidden),
        "gru": 3 * (weights + 2 * hidden),
    }

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
from course_support.gradcheck import check_gradients
from minidl.components.g15_gru.sequence import GRUSequence


def test_zero_weights_keep_halving_initial_state():
    values = (
        np.zeros((1, 3, 1)),
        np.array([[8.0]]),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.zeros(3),
        np.zeros(3),
    )
    (ys, h), _ = GRUSequence().forward(values, attrs={})
    np.testing.assert_allclose(ys, [[[4.0], [2.0], [1.0]]])
    np.testing.assert_allclose(h, [[1.0]])


def test_gru_sequence_gradients_combine_output_and_final_state_paths():
    rng = np.random.default_rng(115)
    shapes = [(1, 3, 2), (1, 2), (2, 6), (2, 6), (6,), (6,)]
    values = tuple(rng.normal(0, 0.3, s) for s in shapes)
    seeds = (rng.normal(size=(1, 3, 2)), rng.normal(size=(1, 2)))
    check_gradients(GRUSequence(), values, seeds)
