from types import SimpleNamespace

import numpy as np
import pytest

from minidl.components.g07_optim_ann.mlp import build_mlp
from minidl.components.g07_optim_ann.optimizers import Adam, SGD


class Parameter:
    def __init__(self, values, grad=None):
        self.data = np.array(values, dtype=float)
        self.grad = grad

    def zero_grad(self):
        self.grad = None


def test_sgd_multiple_steps_and_repeated_parameter():
    a = Parameter([2, -3])
    b = Parameter([1])
    optim = SGD([a, b, a], lr=0.25)
    for ga, gb in [([2.0, -4.0], [1.0]), ([-1.0, 2.0], None), ([3.0, 0.0], [-2.0])]:
        a.grad = np.array(ga)
        b.grad = None if gb is None else np.array(gb)
        optim.step()
    np.testing.assert_allclose(a.data, [1, -2.5])
    np.testing.assert_allclose(b.data, [1.25])


@pytest.mark.parametrize("optimizer", [SGD, Adam])
def test_zero_grad_preserves_parameters(optimizer):
    p = Parameter([2, -3], np.array([1.0, 2.0]))
    optim = optimizer([p], lr=0.1)
    optim.zero_grad()
    assert p.grad is None
    optim.step()
    np.testing.assert_array_equal(p.data, [2, -3])


def test_adam_bias_correction_and_state_per_parameter():
    a, b = Parameter([2]), Parameter([8])
    optim = Adam([a, b], lr=0.2, betas=(0.5, 0.5), eps=1e-12)
    a.grad = np.array([2.0])
    optim.step()
    assert a.data[0] == pytest.approx(1.8)
    assert b.data[0] == 8
    a.grad, b.grad = np.array([0.0]), np.array([-3.0])
    optim.step()
    assert a.data[0] == pytest.approx(1.8 - 0.2 / np.sqrt(3))
    assert b.data[0] == pytest.approx(8.2)
    a.grad, b.grad = np.array([1.0]), None
    optim.step()
    assert a.data[0] == pytest.approx(1.8 - 0.2 / np.sqrt(3) - 0.2 * 3 / np.sqrt(14))
    assert b.data[0] == pytest.approx(8.2)


def test_mlp_layer_order_and_widths_with_injected_layers():
    calls = []

    def linear(in_dim, out_dim):
        calls.append(("build_linear", in_dim, out_dim))

        def forward(x):
            assert x.shape[-1] == in_dim
            calls.append(("apply_linear", in_dim, out_dim))
            return np.full((*x.shape[:-1], out_dim), out_dim)

        return forward

    def relu(x):
        calls.append(("relu", x.shape[-1]))
        return np.maximum(x, 0)

    model = build_mlp(SimpleNamespace(linear=linear, relu=relu), 2, 5, 3)
    assert model(np.ones((4, 2))).shape == (4, 3)
    assert [call for call in calls if call[0] != "build_linear"] == [
        ("apply_linear", 2, 5),
        ("relu", 5),
        ("apply_linear", 5, 3),
    ]

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

from types import SimpleNamespace
import numpy as np
from minidl.components.g07_optim_ann.momentum import MomentumSGD


def test_momentum_continues_after_state_round_trip():
    p = SimpleNamespace(data=np.array([2.0]), grad=np.array([1.0]))
    optim = MomentumSGD([p, p], lr=0.1, momentum=0.5)
    optim.step()
    np.testing.assert_allclose(p.data, [1.9])
    state = optim.state_dict()
    q = SimpleNamespace(data=p.data.copy(), grad=np.array([0.0]))
    resumed = MomentumSGD([q], lr=1.0, momentum=0.0)
    resumed.load_state_dict(state)
    p.grad = np.array([0.0])
    optim.step()
    resumed.step()
    np.testing.assert_allclose(q.data, [1.85])
    np.testing.assert_array_equal(q.data, p.data)
    state["velocity"][0][:] = 999
    assert optim.state_dict()["velocity"][0][0] == 0.5
