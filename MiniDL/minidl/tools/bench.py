"""Run real forward/backward CPU workloads and write a benchmark report."""

import argparse
import time
import numpy as np
from .benchmark import benchmark, write_report
from .analysis import summarize_samples
from ..models import MLP, LeNet, SequenceClassifier
from .. import functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/benchmark.json")
    args = parser.parse_args()
    workloads = [
        ("ann", MLP(4, 8, 2), np.ones((8, 4))),
        ("cnn", LeNet(), np.ones((4, 1, 16, 16))),
        ("lstm", SequenceClassifier(2, 8, 2), np.ones((8, 6, 2))),
    ]
    rows = []
    for name, model, x in workloads:

        def step():
            for p in model.parameters():
                p.zero_grad()
            loss = F.mse(model(x), np.zeros((len(x), 2)))
            loss.backward()
            return float(loss.data)

        result = benchmark(
            step, (), warmup=2, repeats=7, clock=time.perf_counter, validate=np.isfinite
        )
        result.update(
            task=name,
            shape=list(x.shape),
            dtype=str(x.dtype),
            version="0.2.0",
            warmup=2,
            repeats=7,
        )
        result["statistics"] = summarize_samples(result["samples"])
        rows.append(result)
    from pathlib import Path

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_report(rows, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
