"""NumPy CPU deep learning framework with inspectable local derivatives."""

from .runtime.autograd import Tensor, apply, backward, no_grad

__version__ = "0.2.0"
__all__ = ["Tensor", "apply", "backward", "no_grad"]
