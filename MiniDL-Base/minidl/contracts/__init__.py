"""Shared NumPy operator contract. Each forward call owns its cache."""

from typing import Any, Mapping, Protocol

from numpy import ndarray


class Operator(Protocol):
    def forward(
        self, inputs: tuple[ndarray, ...], *, attrs: Mapping[str, Any]
    ) -> tuple[tuple[ndarray, ...], Any]: ...

    def backward(
        self, cache: Any, output_grads: tuple[ndarray | None, ...]
    ) -> tuple[ndarray | None, ...]: ...
