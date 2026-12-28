"""Optional independent numerical comparisons; PyTorch is never a runtime backend."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as TF

from minidl.components.g05_modules import LinearOp
from minidl.components.g08_conv import GeneralConv2d
from minidl.components.g09_pool import GeneralPool2d
from minidl.components.g16_attention_ops import LayerNorm
from minidl.components.g17_self_attention import ScaledDotProduct
from minidl.components.g06_losses import ConfigurableCrossEntropy
from minidl.components.g14_lstm import LSTMCell
from minidl.components.g15_gru import GRUCell


def compare(op, values, reference):
    rng = np.random.default_rng(311)
    outputs, cache = op.forward(values, attrs={})
    arrays = [torch.tensor(x, requires_grad=x.dtype.kind == "f") for x in values]
    expected = reference(*arrays)
    expected = expected if isinstance(expected, tuple) else (expected,)
    seeds = tuple(rng.normal(size=y.shape) for y in outputs)
    total = sum((y * torch.tensor(seed)).sum() for y, seed in zip(expected, seeds))
    total.backward()
    actual_grads = op.backward(cache, seeds)
    for actual, want in zip(outputs, expected):
        np.testing.assert_allclose(actual, want.detach().numpy(), atol=1e-9, rtol=1e-8)
    for x, actual in zip(arrays, actual_grads):
        if x.requires_grad:
            np.testing.assert_allclose(actual, x.grad.numpy(), atol=1e-8, rtol=1e-7)


def randoms(*shapes):
    rng = np.random.default_rng(2026)
    return tuple(rng.normal(0, 0.4, s) for s in shapes)


def test_linear_matches_pytorch():
    compare(LinearOp(), randoms((2, 3, 4), (5, 4), (5,)), TF.linear)


def test_strided_padded_convolution_matches_pytorch():
    compare(
        GeneralConv2d(2, 1),
        randoms((2, 2, 5, 6), (3, 2, 2, 3), (3,)),
        lambda x, w, b: TF.conv2d(x, w, b, stride=2, padding=1),
    )


@pytest.mark.parametrize("kind", ["max", "avg"])
def test_overlapping_pool_matches_pytorch(kind):
    function = TF.max_pool2d if kind == "max" else TF.avg_pool2d
    compare(
        GeneralPool2d(kind, (2, 3), (1, 2)),
        randoms((2, 2, 4, 6)),
        lambda x: function(x, kernel_size=(2, 3), stride=(1, 2)),
    )


def test_layer_norm_matches_pytorch():
    compare(
        LayerNorm(),
        randoms((2, 3, 4), (4,), (4,)),
        lambda x, w, b: TF.layer_norm(x, (4,), w, b, eps=1e-5),
    )


def test_masked_attention_matches_pytorch():
    q, k, v = randoms((1, 2, 3, 4), (1, 2, 3, 4), (1, 2, 3, 5))
    blocked = np.triu(np.ones((3, 3), dtype=bool), 1)
    compare(
        ScaledDotProduct(),
        (q, k, v, blocked),
        lambda q, k, v, m: TF.scaled_dot_product_attention(q, k, v, attn_mask=~m),
    )


def test_cross_entropy_matches_pytorch():
    (x,) = randoms((3, 4))
    compare(
        ConfigurableCrossEntropy(),
        (x, np.array([2, -100, 0])),
        lambda x, t: TF.cross_entropy(x, t.long(), ignore_index=-100),
    )


def test_lstm_forward_and_local_gradients_match_torch_equations():
    values = randoms((2, 3), (2, 2), (2, 2), (3, 8), (2, 8), (8,))

    def reference(x, h, c, wx, wh, b):
        i, f, g, o = (TF.linear(x, wx.T, b) + TF.linear(h, wh.T)).chunk(4, -1)
        next_c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        return o.sigmoid() * next_c.tanh(), next_c

    compare(LSTMCell(), values, reference)


def test_gru_reset_after_bias_gradients_match_torch_equations():
    values = randoms((2, 3), (2, 2), (3, 6), (2, 6), (6,), (6,))

    def reference(x, h, wx, wh, bx, bh):
        xr, xz, xn = TF.linear(x, wx.T, bx).chunk(3, -1)
        hr, hz, hn = TF.linear(h, wh.T, bh).chunk(3, -1)
        r, z = (xr + hr).sigmoid(), (xz + hz).sigmoid()
        n = (xn + r * hn).tanh()
        return (1 - z) * n + z * h

    compare(GRUCell(), values, reference)
