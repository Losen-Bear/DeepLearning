"""Correctness-first timing with injectable clocks."""

import json
from pathlib import Path
import statistics


def benchmark(fn, args, *, warmup, repeats, clock, validate):
    if (
        not isinstance(warmup, int)
        or warmup < 0
        or not isinstance(repeats, int)
        or repeats < 1
    ):
        raise ValueError("Invalid repetitions")
    if not validate(fn(*args)):
        raise ValueError("Output validation failed")
    for _ in range(warmup):
        fn(*args)
    samples = []
    for _ in range(repeats):
        start = clock()
        fn(*args)
        samples.append(clock() - start)
    return dict(samples=samples, median=statistics.median(samples))


def write_report(results, path):
    Path(path).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
