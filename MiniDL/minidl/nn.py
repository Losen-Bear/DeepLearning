"""Public trainable NumPy layers assembled from the course components."""

from types import SimpleNamespace
import numpy as np

from .runtime import Tensor, apply
from . import functional as F
from .components.g05_modules.module import Module, Parameter, Linear
from .components.g05_modules.containers import Sequential, count_parameters
from .components.g08_conv.general_conv import GeneralConv2d
from .components.g09_pool.general_pool import GeneralPool2d
from .components.g09_pool.pooling import Flatten as FlattenOp
from .components.g11_regularization.dropout import Dropout as DropoutOp
from .components.g11_regularization.batch_norm import BatchNorm1d as BN1Op
from .components.g11_regularization.batch_norm2d import BatchNorm2d as BN2Op
from .components.g16_attention_ops.layer_norm import LayerNorm as LayerNormOp
from .components.g12_embedding.embedding import Embedding as EmbeddingOp
from .components.g17_self_attention.attention import ScaledDotProduct
from .components.g17_self_attention.positions import sinusoidal_positions
from .components.g16_attention_ops.matrix_mask import causal_mask
from .components.g13_rnn.cell import RNNCell
from .components.g13_rnn.scan import scan
from .components.g14_lstm.cell import LSTMCell
from .components.g15_gru.cell import GRUCell
from .components.g14_lstm.sequence import LSTMSequence
from .components.g15_gru.sequence import GRUSequence
from .components.g18_encoder.multihead import build_multihead
from .components.g18_encoder.block import build_encoder_block
from .components.g18_encoder.stack import build_encoder_stack


class ReLU(Module):
    def forward(self, x):
        return F.relu(x)


class Tanh(Module):
    def forward(self, x):
        return F.tanh(x)


class Flatten(Module):
    def forward(self, x):
        return apply(FlattenOp(), x)[0]


class Conv2d(Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, *, rng=None
    ):
        super().__init__()
        kh, kw = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        )
        if min(in_channels, out_channels, kh, kw) < 1:
            raise ValueError("Positive convolution dimensions required")
        rng = np.random.default_rng() if rng is None else rng
        scale = np.sqrt(2 / (in_channels * kh * kw))
        self.register_parameter(
            "weight",
            Parameter(rng.normal(0, scale, (out_channels, in_channels, kh, kw))),
        )
        self.register_parameter("bias", Parameter(np.zeros(out_channels)))
        self.op = GeneralConv2d(stride, padding)

    def forward(self, x):
        return apply(self.op, x, self.weight, self.bias)[0]


class MaxPool2d(Module):
    def __init__(self, kernel_size=2, stride=None, *, kind="max"):
        super().__init__()
        kernel = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        )
        stride = (
            kernel
            if stride is None
            else (stride, stride) if isinstance(stride, int) else stride
        )
        self.op = GeneralPool2d(kind, kernel, stride)

    def forward(self, x):
        return apply(self.op, x)[0]


class AvgPool2d(MaxPool2d):
    def __init__(self, kernel_size=2, stride=None):
        super().__init__(kernel_size, stride, kind="avg")


class Dropout(Module):
    def __init__(self, p=0.5, *, rng=None):
        super().__init__()
        self.op = DropoutOp(p, np.random.default_rng() if rng is None else rng)

    def forward(self, x):
        return apply(self.op, x, training=self.training)[0]


class BatchNorm1d(Module):
    operator = BN1Op

    def __init__(self, features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.op = self.operator(features, eps, momentum)
        self.register_parameter("weight", Parameter(np.ones(features)))
        self.register_parameter("bias", Parameter(np.zeros(features)))
        self.register_buffer("running_mean", self.op.running_mean)
        self.register_buffer("running_var", self.op.running_var)

    def forward(self, x):
        return apply(self.op, x, self.weight, self.bias, training=self.training)[0]


class BatchNorm2d(BatchNorm1d):
    operator = BN2Op


class LayerNorm(Module):
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.register_parameter("weight", Parameter(np.ones(width)))
        self.register_parameter("bias", Parameter(np.zeros(width)))

    def forward(self, x):
        return apply(LayerNormOp(), x, self.weight, self.bias, eps=self.eps)[0]


class Embedding(Module):
    def __init__(self, vocab_size, width, padding_idx=None, *, rng=None):
        super().__init__()
        if vocab_size < 1 or width < 1:
            raise ValueError("Positive embedding sizes required")
        rng = np.random.default_rng() if rng is None else rng
        weights = rng.normal(0, 0.15, (vocab_size, width))
        if padding_idx is not None:
            weights[padding_idx] = 0
        self.register_parameter("weight", Parameter(weights))
        self.op = EmbeddingOp(padding_idx)

    def forward(self, ids):
        return apply(self.op, ids, self.weight)[0]


class Recurrent(Module):
    """Single-layer recurrent model with graph or explicit sequence backward."""

    def __init__(self, input_size, hidden_size, kind="rnn", *, rng=None, backend="graph"):
        super().__init__()
        if kind not in {"rnn", "lstm", "gru"} or min(input_size, hidden_size) < 1:
            raise ValueError("Invalid recurrent configuration")
        rng = np.random.default_rng() if rng is None else rng
        self.kind, self.hidden_size = kind, hidden_size
        if backend not in {"graph", "sequence"} or (kind == "rnn" and backend != "graph"):
            raise ValueError("Sequence backend supports LSTM and GRU")
        self.backend = backend
        gates = {"rnn": 1, "lstm": 4, "gru": 3}[kind]
        scale = 1 / np.sqrt(hidden_size)
        self.register_parameter(
            "weight_ih",
            Parameter(rng.normal(0, scale, (input_size, gates * hidden_size))),
        )
        self.register_parameter(
            "weight_hh",
            Parameter(rng.normal(0, scale, (hidden_size, gates * hidden_size))),
        )
        self.register_parameter("bias", Parameter(np.zeros(gates * hidden_size)))
        if kind == "gru":
            self.register_parameter("bias_hh", Parameter(np.zeros(gates * hidden_size)))

    def forward(self, x, state=None):
        if len(x.shape) != 3 or x.shape[-1] != self.weight_ih.shape[0]:
            raise ValueError("Recurrent input expects (B,T,D)")
        if state is None:
            h = Tensor(np.zeros((x.shape[0], self.hidden_size)))
            state = (h, Tensor(np.zeros(h.shape))) if self.kind == "lstm" else h
        parameters = (self.weight_ih, self.weight_hh, self.bias)

        if self.backend == "sequence":
            if self.kind == "lstm":
                ys, h, c = apply(LSTMSequence(), x, *state, *parameters)
                return ys, (h, c)
            ys, h = apply(GRUSequence(), x, state, *parameters, self.bias_hh)
            return ys, h

        def step(xt, old):
            if self.kind == "lstm":
                h, c = apply(LSTMCell(), xt, *old, *parameters)
                return h, (h, c)
            op = RNNCell() if self.kind == "rnn" else GRUCell()
            extra = (self.bias_hh,) if self.kind == "gru" else ()
            (h,) = apply(op, xt, old, *parameters, *extra)
            return h, h

        return scan(step, x, state, slice_time=F.slice_time, stack=F.stack)


class RNN(Recurrent):
    def __init__(self, input_size, hidden_size, **kwargs):
        super().__init__(input_size, hidden_size, "rnn", **kwargs)


class LSTM(Recurrent):
    def __init__(self, input_size, hidden_size, **kwargs):
        super().__init__(input_size, hidden_size, "lstm", **kwargs)


class GRU(Recurrent):
    def __init__(self, input_size, hidden_size, **kwargs):
        super().__init__(input_size, hidden_size, "gru", **kwargs)


def make_api(rng=None):
    """Single explicit wiring point shared by fixture builders and real models."""
    rng = np.random.default_rng() if rng is None else rng
    api = SimpleNamespace(
        linear=lambda i, o: Linear(i, o, rng=rng),
        relu=F.relu,
        conv2d=lambda i, o: Conv2d(i, o, rng=rng),
        pool2d=lambda: MaxPool2d(),
        flatten=lambda x: apply(FlattenOp(), x)[0],
        layer_norm=LayerNorm,
        reshape=F.reshape,
        transpose=F.transpose,
        attention=lambda q, k, v, blocked: apply(
            ScaledDotProduct(), q, k, v, False if blocked is None else blocked
        )[0],
        add=F.add,
        positions=sinusoidal_positions,
        causal_mask=causal_mask,
        embedding=lambda v, d: Embedding(v, d, rng=rng),
        batch_norm2d=BatchNorm2d,
        dropout=lambda p: Dropout(p, rng=rng),
    )
    api.multihead = lambda d, h: build_multihead(api, d, h)
    api.encoder_block = lambda d, h, f: build_encoder_block(api, d, h, f)
    api.block = lambda d, c: build_encoder_stack(
        api, d, c.get("heads", 2), c.get("ffn_width", 2 * d), c.get("depth", 1)
    )
    return api


class MultiHeadAttention(Module):
    def __init__(self, width, heads, *, rng=None):
        super().__init__()
        self.register_module("attention", build_multihead(make_api(rng), width, heads))

    def forward(self, x, blocked=None):
        return self.attention(x, blocked)


class TransformerEncoder(Module):
    def __init__(self, width, heads, ffn_width, depth=1, *, rng=None):
        super().__init__()
        self.register_module(
            "encoder",
            build_encoder_stack(make_api(rng), width, heads, ffn_width, depth),
        )

    def forward(self, x, blocked=None):
        return self.encoder(x, blocked)


# G21/G22 adapters: shared wiring; local numerical rules belong to the groups.
from .components.g21_upsampling import NearestUpsample2d, BilinearUpsample2d, ConvTranspose2dOp
from .components.g21_upsampling.upsampling import positive_pair
from .components.g22_cross_attention import MultiHeadCrossAttentionOp


class Upsample2d(Module):
    def __init__(self, scale_factor=2, mode="nearest"):
        super().__init__()
        if mode not in {"nearest", "bilinear"}:
            raise ValueError("mode must be nearest or bilinear")
        self.op = (NearestUpsample2d if mode == "nearest" else BilinearUpsample2d)(scale_factor)

    def forward(self, x):
        return apply(self.op, x)[0]


class ConvTranspose2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, output_padding=0, *, seed=0):
        super().__init__()
        kh, kw = positive_pair(kernel_size, "kernel_size")
        if min(in_channels, out_channels) < 1:
            raise ValueError("Positive channels required")
        rng = np.random.default_rng(seed)
        self.register_parameter("weight", Parameter(rng.normal(0, np.sqrt(2/(in_channels*kh*kw)), (in_channels,out_channels,kh,kw))))
        self.register_parameter("bias", Parameter(np.zeros(out_channels)))
        self.op = ConvTranspose2dOp(stride, padding, output_padding)

    def forward(self, x):
        return apply(self.op, x, self.weight, self.bias)[0]


class MultiHeadCrossAttention(Module):
    def __init__(self, query_width, context_width, model_width, num_heads=2, out_width=None, *, seed=0):
        super().__init__()
        out_width = query_width if out_width is None else out_width
        self.op = MultiHeadCrossAttentionOp(num_heads)
        if min(query_width,context_width,model_width,out_width) < 1 or model_width % num_heads:
            raise ValueError("Invalid projection dimensions")
        rng = np.random.default_rng(seed)
        for name, shape in {'wq':(query_width,model_width), 'wk':(context_width,model_width), 'wv':(context_width,model_width), 'wo':(model_width,out_width)}.items():
            self.register_parameter(name, Parameter(rng.normal(0, 1/np.sqrt(shape[0]), shape)))

    def forward(self, query, context, blocked=None):
        if blocked is None:
            blocked = np.zeros((query.shape[0],query.shape[1],context.shape[1]),dtype=bool)
        return apply(self.op, query, context, self.wq, self.wk, self.wv, self.wo, blocked)[0]
