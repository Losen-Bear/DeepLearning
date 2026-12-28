from types import SimpleNamespace

import numpy as np
import pytest

from minidl.components.g18_encoder.block import build_encoder_block
from minidl.components.g18_encoder.multihead import build_multihead


def test_multihead_splits_features_in_order_and_projects_four_times():
    x = np.arange(24.0).reshape(2, 3, 4)
    mask = np.eye(3, dtype=bool)
    widths, projected, seen_masks = [], [], []

    def linear(i, o):
        widths.append((i, o))

        def projection(values):
            projected.append(values.copy())
            return values

        return projection

    def attention(q, k, v, blocked):
        seen_masks.append(blocked)
        for array in (q, k, v):
            np.testing.assert_array_equal(array[:, 0], x[..., :2])
            np.testing.assert_array_equal(array[:, 1], x[..., 2:])
        return v + np.array([10, 20]).reshape(1, 2, 1, 1)

    api = SimpleNamespace(
        linear=linear, reshape=np.reshape, transpose=np.transpose, attention=attention
    )
    model = build_multihead(api, 4, 2)
    result = model(x, mask)
    np.testing.assert_array_equal(result, x + [10, 10, 20, 20])
    assert widths == [(4, 4)] * 4
    assert len(projected) == 4
    np.testing.assert_array_equal(seen_masks[0], mask)


@pytest.mark.parametrize("heads", [0, 3])
def test_multihead_rejects_invalid_head_configuration(heads):
    with pytest.raises(ValueError):
        build_multihead(SimpleNamespace(), 4, heads)


@pytest.mark.parametrize("zero", [True, False])
def test_encoder_two_pre_ln_residual_paths_and_mask(zero):
    events = []
    x = np.array([[[2.0, 5.0], [1.0, 7.0]]])
    mask = np.array([[False, True], [False, False]])

    def layer_norm(width):
        assert width == 2

        def normalize(values):
            events.append(("norm", values.copy()))
            return values + 10

        return normalize

    def multihead(width, heads):
        assert (width, heads) == (2, 1)

        def attention(values, blocked):
            events.append(("attention", values.copy()))
            np.testing.assert_array_equal(blocked, mask)
            return np.zeros_like(values) if zero else np.full_like(values, 3.0)

        return attention

    def linear(in_dim, out_dim):
        def apply(values):
            assert values.shape[-1] == in_dim
            events.append(("ffn", values.copy()))
            shape = (*values.shape[:-1], out_dim)
            if zero:
                return np.zeros(shape)
            return np.full(shape, 4.0) if out_dim == 2 else np.full(shape, 6.0)

        return apply

    api = SimpleNamespace(
        layer_norm=layer_norm,
        multihead=multihead,
        linear=linear,
        add=np.add,
        relu=lambda x: np.maximum(x, 0),
    )
    model = build_encoder_block(api, 2, 1, 3)
    out = model(x, mask)
    np.testing.assert_array_equal(out, x if zero else x + 7)
    assert [name for name, _ in events] == ["norm", "attention", "norm", "ffn", "ffn"]
    np.testing.assert_array_equal(events[1][1], x + 10)
    np.testing.assert_array_equal(events[2][1], x if zero else x + 3)
    np.testing.assert_array_equal(events[3][1], x + (10 if zero else 13))

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

from types import SimpleNamespace
import numpy as np
import pytest
from minidl.components.g18_encoder.stack import build_encoder_stack


def test_encoder_stack_creates_distinct_blocks_and_passes_mask():
    seen = []
    mask = np.eye(2, dtype=bool)

    def factory(d, h, f):
        offset = len(seen) + 1

        def layer(x, blocked):
            assert blocked is mask
            return x + offset

        seen.append(layer)
        return layer

    model = build_encoder_stack(SimpleNamespace(encoder_block=factory), 4, 2, 8, 3)
    assert len({id(x) for x in model.blocks}) == 3
    np.testing.assert_array_equal(
        model(np.zeros((1, 2, 4)), mask), np.full((1, 2, 4), 6)
    )


def test_factory_reusing_one_block_is_rejected():
    one = lambda x, mask: x
    with pytest.raises(ValueError):
        build_encoder_stack(
            SimpleNamespace(encoder_block=lambda *args: one), 4, 2, 8, 2
        )
