"""Compatibility exports for the canonical G01/G03 implementations."""

from ..components.g01_tensor.tensor import Tensor
from ..components.g03_autograd.engine import apply, backward, no_grad

__all__ = ["Tensor", "apply", "backward", "no_grad"]
