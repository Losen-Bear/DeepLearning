import numpy as np

from minidl import Tensor
from minidl.components.g14_lstm import lstm_step
from minidl.examples.__main__ import train_linear, train_lstm
from minidl.runtime.training import mse


def test_two_steps_propagate_through_both_states_and_accumulate_shared_weights():
    rng = np.random.default_rng(9)
    shapes = ((1, 2), (1, 2), (1, 2), (1, 2), (2, 8), (2, 8), (8,))
    values = tuple(rng.normal(0, 0.45, shape) for shape in shapes)

    def objective(args):
        x0, x1, h0, c0, *parameters = args
        state = lstm_step(x0, (h0, c0), parameters)
        h1, _ = lstm_step(x1, state, parameters)
        return mse(h1, [[0.3, -0.2]])

    tensors = tuple(Tensor(value, requires_grad=True) for value in values)
    loss = objective(tensors)
    loss.backward()
    for i in (0, 3, 4):
        positive = [value.copy() for value in values]
        negative = [value.copy() for value in values]
        positive[i].flat[0] += 1e-6
        negative[i].flat[0] -= 1e-6
        numerical = (objective(positive).data - objective(negative).data) / 2e-6
        assert abs(numerical) > 1e-6
        np.testing.assert_allclose(tensors[i].grad.flat[0], numerical, atol=1e-7)
    first_grad = tensors[4].grad.copy()
    loss.backward()
    np.testing.assert_allclose(tensors[4].grad, 2 * first_grad)


def test_training_examples_reduce_loss_and_update_real_weights():
    linear = train_linear()
    assert linear["final_loss"] < 1e-10
    np.testing.assert_allclose([linear["weight"], linear["bias"]], [2, 1], atol=1e-4)
    lstm = train_lstm()
    assert lstm["final_loss"] < 0.5 * lstm["initial_loss"]
    assert lstm["lstm_weight_change"] > 0.01
