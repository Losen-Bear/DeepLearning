"""Runtime entry points. No student component is imported at startup."""

from .autograd import Tensor, apply, backward
from .registry import load_component

__all__ = ["Tensor", "apply", "backward", "load_component"]
