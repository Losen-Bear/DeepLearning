import numpy as np
import pytest

from minidl.components.g12_embedding.batching import pad_batch
from minidl.components.g12_embedding.embedding import Embedding


def test_embedding_forward_and_duplicate_gradient_accumulation():
    op = Embedding(padding_idx=0)
    ids = np.array([[2, 2, 0], [1, 3, 2]])
    weight = np.arange(10.0).reshape(5, 2)
    (out,), cache = op.forward((ids, weight), attrs={})
    expected = weight[ids].copy()
    expected[ids == 0] = 0
    np.testing.assert_array_equal(out, expected)
    seed = np.arange(1.0, 13.0).reshape(2, 3, 2)
    dids, dw = op.backward(cache, (seed,))
    assert dids is None
    np.testing.assert_array_equal(dw, [[0, 0], [7, 8], [15, 18], [9, 10], [0, 0]])


@pytest.mark.parametrize("index", [-1, 4])
def test_embedding_rejects_out_of_range_indices(index):
    with pytest.raises((ValueError, IndexError)):
        Embedding().forward((np.array([[index]]), np.zeros((4, 2))), attrs={})


def test_unconfigured_padding_does_not_skip_vocab_row_zero():
    op = Embedding()
    (y,), cache = op.forward(
        (np.array([[0]]), np.array([[3.0, 4.0], [5.0, 6.0]])), attrs={}
    )
    np.testing.assert_array_equal(y, [[[3, 4]]])
    np.testing.assert_array_equal(
        op.backward(cache, (np.ones_like(y),))[1], [[1, 1], [0, 0]]
    )


def test_padding_shapes_values_and_mask_for_variable_lengths():
    ids, lengths, blocked = pad_batch([[3, 2, 1], [], [7]], pad_id=9)
    np.testing.assert_array_equal(ids, [[3, 2, 1], [9, 9, 9], [7, 9, 9]])
    np.testing.assert_array_equal(lengths, [3, 0, 1])
    np.testing.assert_array_equal(blocked, [[0, 0, 0], [1, 1, 1], [0, 1, 1]])
    assert blocked.dtype == np.bool_
    assert ids.dtype.kind in "iu"


def test_padding_symbol_in_real_data_is_distinguished_by_length():
    _, lengths, blocked = pad_batch([[0, 2], [1]], pad_id=0)
    np.testing.assert_array_equal(lengths, [2, 1])
    np.testing.assert_array_equal(blocked, [[False, False], [False, True]])

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from minidl.components.g12_embedding.loader import batch_indices, restore_order


def test_buckets_are_sorted_stably_without_losing_last_batch():
    result = batch_indices([5, 1, 4, 1, 3], 2, shuffle=False, bucket=True)
    assert [list(batch) for batch in result] == [[1, 3], [4, 2], [0]]
    assert batch_indices([], 2) == []


def test_seeded_shuffle_is_repeatable_and_covers_samples():
    a = batch_indices(list(range(17)), 3, seed=4, shuffle=True, bucket=False)
    b = batch_indices(list(range(17)), 3, seed=4, shuffle=True, bucket=False)
    assert [list(x) for x in a] == [list(x) for x in b]
    assert sorted(i for batch in a for i in batch) == list(range(17))


def test_restore_order_and_reject_duplicate_indices():
    values = np.array([[20, 21], [0, 1], [10, 11]])
    np.testing.assert_array_equal(
        restore_order(values, [2, 0, 1]), [[0, 1], [10, 11], [20, 21]]
    )
    with pytest.raises(ValueError):
        restore_order(values, [0, 0, 1])
