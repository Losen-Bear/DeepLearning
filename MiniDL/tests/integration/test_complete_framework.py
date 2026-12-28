"""Real components, model trees, persistence, and complete training routes."""

import numpy as np
import pytest

from minidl import Tensor, no_grad
from minidl import functional as F
from minidl.nn import BatchNorm2d, Dropout, MultiHeadAttention, TransformerEncoder, Recurrent
from minidl.components.g20_checkpoint import save_weights, load_weights
from minidl.models import TinyLanguageModel, LeNet
from minidl.runtime.registry import load_component, component_inventory
from minidl.examples.suite import run_route


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_student_sequence_backward_matches_graph_unrolled_backward(kind):
    graph = Recurrent(2, 3, kind, rng=np.random.default_rng(94), backend="graph")
    sequence = Recurrent(2, 3, kind, rng=np.random.default_rng(94), backend="sequence")
    x = np.random.default_rng(95).normal(size=(2, 4, 2))
    first, state1 = graph(x)
    second, state2 = sequence(x)
    np.testing.assert_allclose(first.data, second.data)
    parts1 = state1 if isinstance(state1, tuple) else (state1,)
    parts2 = state2 if isinstance(state2, tuple) else (state2,)
    loss1, loss2 = first.sum(), second.sum()
    for a, b in zip(parts1, parts2):
        loss1, loss2 = loss1 + a.sum(), loss2 + b.sum()
    loss1.backward()
    loss2.backward()
    for a, b in zip(graph.parameters(), sequence.parameters()):
        np.testing.assert_allclose(a.grad, b.grad, atol=1e-10, rtol=1e-8)


def test_regularized_cnn_registers_and_trains_student_normalization_and_dropout():
    model = LeNet(seed=96, regularized=True)
    modules = [module for _, module in model._walk()]
    assert sum(isinstance(module, BatchNorm2d) for module in modules) == 2
    assert sum(isinstance(module, Dropout) for module in modules) == 1
    x = np.random.default_rng(96).normal(size=(3, 1, 16, 16))
    model.train()
    loss = F.cross_entropy(model(x), np.array([0, 1, 0]))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    buffers = dict(model.named_buffers())
    assert len(buffers) == 4
    assert any(np.any(value != 0) for name, value in buffers.items() if name.endswith("running_mean"))


def test_all_22_groups_resolve_to_real_modules():
    assert len(component_inventory()) == 22
    for group in component_inventory():
        assert load_component(group) is not None


def test_public_tensor_math_and_no_grad_share_one_engine():
    x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
    loss = ((x @ np.array([[2.0], [3.0]])).mean() + x.sum()) / 2
    loss.backward()
    np.testing.assert_allclose(x.grad, [[1.0, 1.25], [1.0, 1.25]])
    with no_grad():
        y = x * x
    assert not y.requires_grad and y._node is None


@pytest.mark.parametrize("kind", ["attention", "encoder"])
def test_real_transformer_components_register_and_differentiate_parameters(kind):
    rng = np.random.default_rng(57)
    model = (
        MultiHeadAttention(6, 2, rng=rng)
        if kind == "attention"
        else TransformerEncoder(6, 2, 10, 2, rng=rng)
    )
    x = Tensor(rng.normal(size=(2, 4, 6)), requires_grad=True)
    mask = np.triu(np.ones((4, 4), dtype=bool), 1)
    out = model(x, mask)
    loss = F.mse(out, rng.normal(size=out.shape))
    loss.backward()
    assert x.grad.shape == x.shape and np.isfinite(x.grad).all()
    parameters = list(model.parameters())
    assert parameters and all(
        p.grad is not None and np.isfinite(p.grad).all() for p in parameters
    )


def test_batchnorm_buffers_round_trip_and_dropout_eval(tmp_path):
    rng = np.random.default_rng(58)
    model = BatchNorm2d(2)
    model(rng.normal(5, 2, (3, 2, 3, 3)))
    path = tmp_path / "bn.npz"
    save_weights(model, path)
    restored = BatchNorm2d(2)
    load_weights(restored, path)
    model.eval()
    restored.eval()
    x = rng.normal(size=(2, 2, 3, 3))
    np.testing.assert_array_equal(model(x).data, restored(x).data)
    dropout = Dropout(0.5, rng=rng).eval()
    np.testing.assert_array_equal(dropout(x).data, x)


def test_future_tokens_cannot_change_past_language_model_logits():
    model = TinyLanguageModel(5, 8, 2, 2, seed=60).eval()
    original = np.array([[0, 1, 2, 3, 4]])
    changed = np.array([[0, 1, 2, 0, 0]])
    with no_grad():
        np.testing.assert_allclose(
            model(original).data[:, :3], model(changed).data[:, :3], atol=1e-12
        )


@pytest.mark.parametrize(
    "route", ["ann", "cnn", "rnn", "lstm_classifier", "gru", "transformer"]
)
def test_all_training_routes_and_checkpoint_predictions(route, tmp_path):
    report = run_route(route, output=tmp_path, verbose=False)
    assert report["accepted"]
    assert report["checkpoint_equal"]
    assert report["changed_parameter_tensors"] > 0
