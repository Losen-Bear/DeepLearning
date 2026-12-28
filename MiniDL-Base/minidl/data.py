"""Offline datasets and reproducible batching."""

from importlib.resources import files
import numpy as np
from .components.g12_embedding.loader import batch_indices
from .components.g19_decoder.language_model import make_lm_batch


def batches(x, y, batch_size, *, rng, shuffle=True):
    groups = batch_indices(
        np.ones(len(x), dtype=int),
        batch_size,
        seed=int(rng.integers(0, 2**31)),
        shuffle=shuffle,
        bucket=False,
    )
    for ids in groups:
        yield x[ids], y[ids]


def digits(seed=0):
    with np.load(
        files("minidl.datasets").joinpath("digits.npz"), allow_pickle=False
    ) as archive:
        x, y = archive["images"], archive["labels"]
    x = np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)[:, None]
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in range(10):
        ids = rng.permutation(np.flatnonzero(y == label))
        cut = int(0.8 * len(ids))
        train.extend(ids[:cut])
        test.extend(ids[cut:])
    return x[train], y[train], x[test], y[test]


def sequence_task(samples, *, seed, length=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.4, (samples, length, 2))
    y = (x[:, :3, 0].sum(axis=1) > 0).astype(np.int64)
    return x, y


def character_task(samples, *, seed, length=12):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, 4, size=(samples, 1))
    tokens = (starts + np.arange(length + 1)[None, :]) % 4
    return make_lm_batch(tokens)
