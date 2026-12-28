import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g16_attention_ops.layer_norm import LayerNorm
from minidl.components.g16_attention_ops.matrix_mask import BatchedMatmul, causal_mask


@pytest.mark.parametrize("prefix", [(2,), (1, 2)])
def test_batched_nonsquare_matmul_forward_and_gradients(prefix):
    rng = np.random.default_rng(16)
    a = rng.normal(size=(*prefix, 2, 3))
    b = rng.normal(size=(*prefix, 3, 4))
    reference = np.einsum("...ij,...jk->...ik", a, b)
    op = BatchedMatmul()
    (out,), _ = op.forward((a, b), attrs={})
    np.testing.assert_allclose(out, reference)
    check_gradients(op, (a, b), (rng.normal(size=reference.shape),))


@pytest.mark.parametrize("length", [1, 3, 5])
def test_causal_mask_blocks_only_strict_future(length):
    mask = causal_mask(length)
    assert mask.shape == (length, length)
    assert mask.dtype == np.bool_
    for i in range(length):
        assert mask[i].tolist() == [j > i for j in range(length)]


def test_layer_norm_does_not_mix_samples_or_token_positions():
    x = np.array([[[1.0, 3.0], [2.0, 6.0]], [[-1.0, -3.0], [1.0, 2.0]]])
    op = LayerNorm()
    gamma, beta = np.array([2.0, 3.0]), np.array([0.2, -0.1])
    attrs = {"eps": 1e-5}
    (original,), _ = op.forward((x, gamma, beta), attrs=attrs)
    changed = x.copy()
    changed[1] *= -10
    changed[0, 1] += 155
    (out,), _ = op.forward((changed, gamma, beta), attrs=attrs)
    np.testing.assert_allclose(out[0, 0], original[0, 0])
    np.testing.assert_allclose(
        out[0, 0], np.array([-2.0, 3.0]) / np.sqrt(1 + 1e-5) + beta
    )


def test_layer_norm_constant_vector_and_all_gradients():
    x = np.array([[0.4, 0.1, 0.8], [0.3, 0.3, 0.3]])
    inputs = (x, np.array([0.5, 1.1, 0.7]), np.array([0.2, 0.8, -0.1]))
    attrs = {"eps": 1e-4}
    op = LayerNorm()
    (out,), _ = op.forward(inputs, attrs=attrs)
    np.testing.assert_allclose(out[1], inputs[2])
    check_gradients(
        op, inputs, (np.array([[1.0, 2.0, -1.0], [-0.1, 0.8, 0.5]]),), attrs=attrs
    )

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from course_support.gradcheck import check_gradients
from minidl.components.g16_attention_ops.broadcast_matmul import BroadcastMatmul


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((2, 3), (2, 1, 3, 2)),
        ((2, 1, 2, 3), (1, 2, 3, 2)),
        ((1, 2, 2, 3), (2, 1, 3, 2)),
    ],
)
def test_broadcast_matmul_restores_both_original_gradient_shapes(left, right):
    rng = np.random.default_rng(116)
    a, b = rng.normal(size=left), rng.normal(size=right)
    op = BroadcastMatmul()
    (y,), _ = op.forward((a, b), attrs={})
    np.testing.assert_allclose(y, np.einsum("...ij,...jk->...ik", a, b))
    check_gradients(op, (a, b), (rng.normal(size=y.shape),))
