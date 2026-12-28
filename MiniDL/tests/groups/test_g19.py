from types import SimpleNamespace

import numpy as np
import pytest

from minidl.components.g19_decoder.language_model import (
    build_decoder,
    generate,
    make_lm_batch,
)


@pytest.mark.parametrize(
    "tokens", [np.array([[8, 2]]), np.array([[8, 5, 2, 3], [1, 9, 1, 4]])]
)
def test_next_token_labels_shift_time_axis_only(tokens):
    inputs, labels = make_lm_batch(tokens)
    np.testing.assert_array_equal(inputs, tokens[:, :-1])
    np.testing.assert_array_equal(labels, tokens[:, 1:])
    assert inputs.dtype == labels.dtype == tokens.dtype


def test_sequence_without_next_token_is_rejected():
    with pytest.raises(ValueError):
        make_lm_batch(np.array([[7]]))


def test_decoder_contacts_embedding_position_mask_and_vocab_head():
    tokens = np.array([[1, 3, 2], [2, 3, 1]])
    width, vocab = 2, 6
    config = {"heads": 1}
    events = []

    def embedding(vocab_size, d):
        assert (vocab_size, d) == (vocab, width)

        def apply(ids):
            events.append("embedding")
            return np.broadcast_to(ids[..., None], (*ids.shape, d))

        return apply

    def positions(t, d):
        assert (t, d) == (3, width)
        events.append("positions")
        return np.arange(t)[:, None] * np.ones((1, d))

    def mask(t):
        events.append("mask")
        return np.triu(np.ones((t, t), dtype=bool), k=1)

    def block(d, block_config):
        assert (d, block_config) == (width, config)

        def apply(x, blocked):
            events.append("block")
            np.testing.assert_array_equal(x[..., 0], tokens + np.arange(3))
            np.testing.assert_array_equal(blocked, [[0, 1, 1], [0, 0, 1], [0, 0, 0]])
            return x + 7

        return apply

    def linear(i, o):
        assert (i, o) == (width, vocab)

        def apply(x):
            events.append("head")
            return np.repeat(x[..., :1], o, axis=-1)

        return apply

    api = SimpleNamespace(
        embedding=embedding,
        positions=positions,
        causal_mask=mask,
        block=block,
        linear=linear,
        add=np.add,
    )
    out = build_decoder(api, vocab, width, config)(tokens)
    assert out.shape == (2, 3, vocab)
    np.testing.assert_array_equal(out[..., 0], tokens + np.arange(3) + 7)
    assert set(events) == {"embedding", "positions", "mask", "block", "head"}
    assert events[-2:] == ["block", "head"]


@pytest.mark.parametrize("steps", [0, 1, 4])
def test_generate_uses_last_logits_and_preserves_prefix(steps):
    prefix = [4, 3]
    seen = []

    def model(batch):
        batch = np.asarray(batch)
        assert batch.ndim == 2 and batch.shape[0] == 1
        seen.append(batch[0].tolist())
        logits = np.zeros((*batch.shape, 5))
        logits[:, 0, 0] = 9
        logits[0, -1, (batch[0, -1] + 1) % 5] = 4
        return logits

    expected = [4, 3, 4, 0, 1, 2]
    np.testing.assert_array_equal(generate(model, prefix, steps), expected[: 2 + steps])
    assert seen == [expected[:i] for i in range(2, 2 + steps)]
    assert prefix == [4, 3]

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
from minidl.components.g19_decoder.decoding import batch_generate


def test_batch_samples_stop_individually_and_return_lengths():
    seen = []

    def model(batch):
        seen.append(batch.copy())
        out = np.zeros((*batch.shape, 5))
        out[0, -1, 4] = 9
        out[1, -1, 2 if len(seen) == 1 else 4] = 9
        return out

    prefix = np.array([[1], [3]])
    result, lengths = batch_generate(model, prefix, 5, eos_id=4, pad_id=0)
    np.testing.assert_array_equal(result, [[1, 4, 0], [3, 2, 4]])
    np.testing.assert_array_equal(lengths, [2, 3])
    np.testing.assert_array_equal(prefix, [[1], [3]])
    assert len(seen) == 2


def test_temperature_sampling_is_reproducible():
    def model(batch):
        return np.broadcast_to(np.array([1.0, 2.0, 3.0, -1000.0]), (*batch.shape, 4))

    arguments = dict(eos_id=3, pad_id=0, temperature=0.7)
    a = batch_generate(
        model, np.array([[1], [2]]), 6, rng=np.random.default_rng(19), **arguments
    )
    b = batch_generate(
        model, np.array([[1], [2]]), 6, rng=np.random.default_rng(19), **arguments
    )
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
