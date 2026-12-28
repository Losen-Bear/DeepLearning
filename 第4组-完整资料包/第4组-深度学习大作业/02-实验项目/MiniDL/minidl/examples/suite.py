"""Complete offline training routes with save/reload and acceptance checks."""

import json
from pathlib import Path
import numpy as np

from .. import Tensor, no_grad
from ..models import MLP, LeNet, SequenceClassifier, TinyLanguageModel
from ..nn import count_parameters
from ..training import fit, evaluate
from ..data import digits, sequence_task, character_task
from ..components.g20_checkpoint.checkpoint import save_weights, load_weights
from ..components.g19_decoder.language_model import generate


def _verify_checkpoint(model, factory, x, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "weights.npz"
    model.eval()
    save_weights(model, path)
    restored = factory()
    load_weights(restored, path)
    restored.eval()
    with no_grad():
        np.testing.assert_array_equal(model(x).data, restored(x).data)
    return str(path)


def run_route(name, *, epochs=None, output="outputs", verbose=True):
    seed = 24
    if name == "ann":
        x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = np.array([0, 1, 1, 0])
        xt, yt = x.copy(), y.copy()
        factory = lambda: MLP(2, 12, 2, seed=seed)
        default_epochs, lr, batch = 250, 0.03, 4
        threshold = 1.0
    elif name == "cnn":
        x, y, xt, yt = digits(seed)
        factory = lambda: LeNet((1, 16, 16), 10, seed=seed, regularized=True)
        default_epochs, lr, batch = 15, 0.005, 64
        threshold = 0.85
    elif name in {"rnn", "lstm_classifier", "gru"}:
        kind = "lstm" if name == "lstm_classifier" else name
        x, y = sequence_task(192, seed=seed)
        xt, yt = sequence_task(96, seed=seed + 1)
        factory = lambda: SequenceClassifier(
            2, 12, 2, kind, seed=seed, backend="graph" if kind == "rnn" else "sequence"
        )
        default_epochs, lr, batch = 100, 0.01, 32
        threshold = 0.8
    elif name == "transformer":
        x, y = character_task(64, seed=seed)
        xt, yt = character_task(32, seed=seed + 1)
        factory = lambda: TinyLanguageModel(4, 12, 3, 1, seed=seed)
        default_epochs, lr, batch = 40, 0.01, 16
        threshold = 0.95
    else:
        raise ValueError(f"Unknown training route: {name}")
    model = factory()
    parameters = list(model.parameters())
    before = [p.data.copy() for p in parameters]
    report = fit(
        model,
        x,
        y,
        epochs=default_epochs if epochs is None else epochs,
        batch_size=batch,
        lr=lr,
        seed=seed,
        validation=(xt, yt),
        verbose=verbose,
    )
    final = evaluate(model, xt, yt)
    changes = [float(np.linalg.norm(p.data - a)) for p, a in zip(parameters, before)]
    result = dict(
        route=name,
        seed=seed,
        parameters=count_parameters(model),
        initial_loss=report["initial"]["loss"],
        train_loss=evaluate(model, x, y)["loss"],
        validation_loss=final["loss"],
        accuracy=final["accuracy"],
        changed_parameter_tensors=sum(c > 1e-12 for c in changes),
        accepted=bool(
            final["accuracy"] >= threshold
            and report["final"]["loss"] < report["initial"]["loss"]
        ),
        threshold=threshold,
    )
    if name == "transformer":
        prefix = np.array([[0, 1, 2, 3, 0]])
        changed = prefix.copy()
        changed[0, 3:] = [1, 2]
        with no_grad():
            np.testing.assert_allclose(
                model(prefix).data[:, :3], model(changed).data[:, :3], atol=1e-10
            )
            result["generated"] = "".join("abcd"[i] for i in generate(model, [0], 12))
        result["causal_check"] = True
    directory = Path(output) / name
    result["checkpoint"] = _verify_checkpoint(model, factory, xt[:4], directory)
    result["checkpoint_equal"] = True
    (directory / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (directory / "history.json").write_text(
        json.dumps(report["history"], indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)
    return result
