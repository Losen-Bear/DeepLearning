"""Shared supervised trainer using the framework's own autodiff and optimizers."""

import numpy as np
from . import functional as F
from .runtime.autograd import no_grad
from .data import batches
from .optim import Adam


def classification_loss(logits, labels):
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), np.asarray(labels).reshape(-1)
    )


def evaluate(model, x, y):
    model.eval()
    with no_grad():
        logits = model(x)
        loss = float(classification_loss(logits, y).data)
        accuracy = float(np.mean(logits.data.argmax(axis=-1) == y))
    return dict(loss=loss, accuracy=accuracy)


def fit(
    model,
    x,
    y,
    *,
    epochs=50,
    batch_size=32,
    lr=0.01,
    seed=0,
    validation=None,
    verbose=False
):
    if epochs < 1 or batch_size < 1 or len(x) != len(y) or len(x) == 0:
        raise ValueError(
            "Training requires nonempty matching data and positive budgets"
        )
    rng = np.random.default_rng(seed)
    parameters = tuple(model.parameters())
    if not parameters:
        raise ValueError("Model has no registered parameters")
    optimizer = Adam(parameters, lr=lr)
    initial = evaluate(model, x, y)
    history = []
    for epoch in range(epochs):
        model.train()
        for xb, yb in batches(x, y, batch_size, rng=rng):
            optimizer.zero_grad()
            loss = classification_loss(model(xb), yb)
            loss.backward()
            gradients = [p.grad for p in parameters if p.grad is not None]
            norm = np.sqrt(sum(float(np.sum(g * g)) for g in gradients))
            if not np.isfinite(norm):
                raise FloatingPointError("Nonfinite training gradient")
            if norm > 5:
                for g in gradients:
                    g *= 5 / norm
            optimizer.step()
        row = dict(epoch=epoch + 1, **evaluate(model, x, y))
        if validation is not None:
            row["validation"] = evaluate(model, *validation)
        history.append(row)
        if verbose and (
            epoch == 0 or (epoch + 1) % max(1, epochs // 5) == 0 or epoch + 1 == epochs
        ):
            print(row, flush=True)
    return dict(
        initial=initial, final=history[-1] if history else initial, history=history
    )
