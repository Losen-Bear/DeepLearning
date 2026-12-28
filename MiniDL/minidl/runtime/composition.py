"""A graph-preserving callable model used by injected layer builders."""

from ..components.g05_modules.module import Module


class Composed(Module):
    def __init__(self, function, children=()):
        super().__init__()
        self.function = function
        for i, child in enumerate(children):
            if isinstance(child, Module):
                self.register_module(f"part_{i}", child)

    def forward(self, *args, **kwargs):
        return self.function(*args, **kwargs)
