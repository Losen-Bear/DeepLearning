import numpy as np
import pytest

from course_support.gradcheck import check_gradients
from minidl.components.g17_self_attention.attention import ScaledDotProduct
from minidl.components.g17_self_attention.positions import sinusoidal_positions


def test_attention_scaling_and_normalization_along_key_axis():
    q = np.array([[[2.0, 0.0], [0.0, 0.0]]])
    k = np.array([[[1.0, 0.0], [0.0, 0.0]]])
    v = np.array([[[1.0, 3.0], [5.0, 7.0]]])
    (out,), _ = ScaledDotProduct().forward(
        (q, k, v, np.zeros((2, 2), dtype=bool)), attrs={}
    )
    weight = 1 / (1 + np.exp(-np.sqrt(2)))
    np.testing.assert_allclose(
        out, [[weight * v[0, 0] + (1 - weight) * v[0, 1], [3, 5]]]
    )


def test_masked_value_has_no_effect_and_all_masked_row_is_zero():
    op = ScaledDotProduct()
    q = k = np.ones((1, 2, 2))
    v = np.array([[[0.1, 0.2], [0.3, 0.4]]])
    blocked = np.array([[False, True], [True, True]])
    (out,), cache = op.forward((q, k, v, blocked), attrs={})
    changed = v.copy()
    changed[0, 1] = 10000
    (after,), _ = op.forward((q, k, changed, blocked), attrs={})
    np.testing.assert_allclose(out, [[[0.1, 0.2], [0, 0]]])
    np.testing.assert_array_equal(after, out)
    dq, dk, dv, dmask = op.backward(cache, (np.ones_like(out),))
    assert dmask is None
    np.testing.assert_allclose(dq, 0, atol=1e-10)
    np.testing.assert_allclose(dk, 0, atol=1e-10)
    np.testing.assert_array_equal(dv, [[[1, 1], [0, 0]]])


def test_attention_gradient_handles_multihead_and_broadcast_mask():
    rng = np.random.default_rng(17)
    q, k, v = (rng.normal(size=(1, 2, 3, 2)) for _ in range(3))
    blocked = np.array([[False, False, True], [False, True, False], [True, True, True]])
    check_gradients(ScaledDotProduct(), (q, k, v, blocked), (rng.normal(size=v.shape),))


@pytest.mark.parametrize("width", [1, 4, 5])
def test_positions_handle_odd_width_and_include_later_frequency_bands(width):
    out = sinusoidal_positions(3, width)
    assert out.shape == (3, width)
    np.testing.assert_allclose(out[0, ::2], 0, atol=1e-12)
    np.testing.assert_allclose(out[0, 1::2], 1, atol=1e-12)
    assert out[2, 0] == pytest.approx(np.sin(2))
    if width >= 4:
        angle = 2 / 10000 ** (2 / width)
        np.testing.assert_allclose(out[2, 2:4], [np.sin(angle), np.cos(angle)])

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from course_support.gradcheck import check_gradients
from minidl.components.g17_self_attention.masks import combine_masks
from minidl.components.g17_self_attention.attention import ScaledDotProduct


def test_combined_mask_blocks_padding_and_future():
    padding = np.array([[False, False, True]])
    original = padding.copy()
    mask = combine_masks(padding, 3, causal=True)
    np.testing.assert_array_equal(mask, [[[[0, 1, 1], [0, 0, 1], [0, 0, 1]]]])
    np.testing.assert_array_equal(padding, original)


def test_cross_attention_different_lengths_and_gradients():
    rng = np.random.default_rng(117)
    q, k, v = (
        rng.normal(size=(1, 2, 3)),
        rng.normal(size=(1, 4, 3)),
        rng.normal(size=(1, 4, 2)),
    )
    mask = combine_masks(np.array([[False, True, False, False]]), 2)
    check_gradients(ScaledDotProduct(), (q, k, v, mask), (rng.normal(size=(1, 2, 2)),))


def test_causal_mask_rejects_ambiguous_cross_length_alignment():
    with pytest.raises(ValueError):
        combine_masks(np.zeros((1, 4), dtype=bool), 2, causal=True)
