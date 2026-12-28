"""Run with python -m minidl.examples linear|lstm."""

import argparse
from collections.abc import Callable

import numpy as np

from ..runtime import Tensor, load_component
from ..runtime.training import SGD, mse


def _fit(forward: Callable, target, optimizer, epochs):
    first = float(mse(forward(), target).data)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = mse(forward(), target)
        loss.backward()
        optimizer.step()
    final = mse(forward(), target)
    return first, float(final.data)


def train_linear():
    linear = load_component("G05").Linear(1, 1, rng=np.random.default_rng(7))
    x = np.linspace(-1, 1, 21).reshape(-1, 1)
    first, final = _fit(
        lambda: linear(x), 2 * x + 1, SGD(linear.parameters(), 0.2), 120
    )
    return {
        "initial_loss": first,
        "final_loss": final,
        "weight": float(linear.weight.data[0, 0]),
        "bias": float(linear.bias.data[0]),
    }


def train_lstm():
    g05 = load_component("G05")
    g14 = load_component("G14")
    rng = np.random.default_rng(14)
    hidden = 4
    sequences = rng.uniform(-0.7, 0.7, (24, 3, 1))
    target = sequences[:, 0, :] + 0.5 * sequences[:, 2, :]
    weights = tuple(
        Tensor(value, requires_grad=True)
        for value in (
            rng.normal(0, 0.35, (1, 4 * hidden)),
            rng.normal(0, 0.25, (hidden, 4 * hidden)),
            np.zeros(4 * hidden),
        )
    )
    readout = g05.Linear(hidden, 1, rng=rng)
    optimizer = SGD((*weights, *readout.parameters()), 0.15)
    initial_weight = weights[0].data.copy()

    def forward():
        state = (np.zeros((len(sequences), hidden)), np.zeros((len(sequences), hidden)))
        for time in range(sequences.shape[1]):
            state = g14.lstm_step(sequences[:, time, :], state, weights)
        return readout(state[0])

    first, final = _fit(forward, target, optimizer, 900)
    change = float(np.linalg.norm(weights[0].data - initial_weight))
    return {"initial_loss": first, "final_loss": final, "lstm_weight_change": change}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "example",
        choices=(
            "linear",
            "lstm",
            "ann",
            "cnn",
            "rnn",
            "lstm_classifier",
            "gru",
            "transformer",
            "all",
        ),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.example not in ("linear", "lstm"):
        from .suite import run_route

        names = (
            ("ann", "cnn", "rnn", "lstm_classifier", "gru", "transformer")
            if args.example == "all"
            else (args.example,)
        )
        for name in names:
            report = run_route(
                name, epochs=args.epochs, output=args.output, verbose=not args.quiet
            )
            if not report["accepted"]:
                raise SystemExit(f"Training acceptance threshold not met: {name}")
        return
    result = train_linear() if args.example == "linear" else train_lstm()
    for name, value in result.items():
        print(f"{name}: {value:.8g}")


if __name__ == "__main__":
    main()
