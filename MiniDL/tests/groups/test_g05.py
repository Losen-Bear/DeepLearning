import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g05_modules import Linear, LinearOp, Module


def test_affine_values_and_batched_gradients():
    x = np.arange(12.0).reshape(2, 3, 2) / 3
    weight = np.array([[2.0, -1.0], [1.0, 3.0]])
    bias = np.array([0.5, -1.0])
    op = LinearOp()
    (out,), _ = op.forward((x, weight, bias), attrs={})
    np.testing.assert_allclose(out[0, 0], [1 / 6, 0])
    seed = np.linspace(-0.4, 0.7, out.size).reshape(out.shape)
    check_gradients(op, (x, weight, bias), (seed,))


def test_shared_parameters_and_recursive_mode():
    layer = Linear(2, 1)
    root = Module()
    root.register_module("first", layer)
    root.register_module("second", layer)
    buffer = np.zeros(2)
    layer.register_buffer("running", buffer)
    assert list(root.named_parameters()) == [
        ("first.weight", layer.weight),
        ("first.bias", layer.bias),
    ]
    assert dict(root.named_buffers())["first.running"] is buffer
    assert list(root.named_buffers())[0][0] == "first.running"
    assert root.eval() is root and not layer.training
    root.train()
    assert root.training and layer.training
    with pytest.raises(ValueError):
        layer.register_module("root", root)


def test_two_forward_calls_keep_separate_caches():
    layer = Linear(2, 1)
    first = layer([[2.0, 3.0]])
    second = layer([[5.0, 7.0]])
    first.backward([[1.0]])
    second.backward([[2.0]])
    np.testing.assert_allclose(layer.weight.grad, [[12.0, 17.0]])
    np.testing.assert_allclose(layer.bias.grad, [3.0])


@pytest.mark.parametrize("shape", [(2, 2), (2, 3, 2), (0, 2)])
def test_linear_preserves_leading_dimensions_and_zero_batch_gradients(shape):
    layer = Linear(2, 3, rng=np.random.default_rng(5))
    x = np.ones(shape)
    out = layer(x)
    assert out.shape == (*shape[:-1], 3)
    out.backward(np.ones_like(out.data))
    samples = int(np.prod(shape[:-1]))
    np.testing.assert_allclose(layer.bias.grad, np.full(3, samples))
    np.testing.assert_allclose(layer.weight.grad, np.full((3, 2), samples))


def test_linear_rejects_wrong_feature_width():
    with pytest.raises(ValueError):
        Linear(3, 2)(np.ones((1, 4)))

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from minidl.components.g05_modules import Linear
from minidl.components.g05_modules.containers import Sequential, count_parameters


def test_sequential_executes_layers_and_exposes_parameters():
    a, b = Linear(2, 3), Linear(3, 1)
    model = Sequential(a, b)
    assert len(model) == 2 and model[-1] is b
    assert list(dict(model.named_parameters())) == [
        "layer_0.weight",
        "layer_0.bias",
        "layer_1.weight",
        "layer_1.bias",
    ]
    assert count_parameters(model) == 13
    x = np.array([[1.0, 2.0]])
    np.testing.assert_allclose(model(x).data, b(a(x)).data)
    model.eval()
    assert not a.training and not b.training
    with pytest.raises(IndexError):
        _ = model[2]


def test_shared_layer_is_counted_once_and_empty_container_is_identity():
    layer = Linear(2, 2)
    assert count_parameters(Sequential(layer, layer)) == 6
    token = object()
    assert Sequential()(token) is token
