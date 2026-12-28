"""Complete trainable models with explicit, stable parameter trees."""

import numpy as np
from . import functional as F
from .nn import Module, Linear, Recurrent, make_api
from .components.g07_optim_ann.mlp import build_mlp
from .components.g10_cnn.lenet import build_lenet
from .components.g19_decoder.language_model import build_decoder


def MLP(in_dim, hidden_dim, out_dim, *, seed=0):
    return build_mlp(make_api(np.random.default_rng(seed)), in_dim, hidden_dim, out_dim)


def LeNet(in_shape=(1, 16, 16), num_classes=2, *, seed=0, regularized=False):
    api = make_api(np.random.default_rng(seed))
    api.regularized = regularized
    return build_lenet(api, in_shape, num_classes)


class SequenceClassifier(Module):
    def __init__(self, input_size, hidden_size, num_classes, kind="lstm", *, seed=0, backend="graph"):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.register_module(
            "recurrent", Recurrent(input_size, hidden_size, kind, rng=rng, backend=backend)
        )
        self.register_module("head", Linear(hidden_size, num_classes, rng=rng))

    def forward(self, x):
        ys, state = self.recurrent(x)
        h = state[0] if isinstance(state, tuple) else state
        return self.head(h)


def TinyLanguageModel(vocab_size, width=16, heads=2, depth=1, *, seed=0):
    api = make_api(np.random.default_rng(seed))
    return build_decoder(
        api, vocab_size, width, dict(heads=heads, depth=depth, ffn_width=width * 2)
    )
