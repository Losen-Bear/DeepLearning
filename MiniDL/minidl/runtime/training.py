"""Compatibility entry points connected to the canonical G06/G07 modules."""

from ..functional import mse
from ..components.g07_optim_ann.optimizers import SGD

__all__ = ["mse", "SGD"]
