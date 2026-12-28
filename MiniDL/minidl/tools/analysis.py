"""Distribution summaries and matched-shape performance comparisons."""

import numpy as np


def summarize_samples(samples):
    values = np.asarray(samples, dtype=float)
    if (
        values.ndim != 1
        or not values.size
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Expected finite nonnegative timings")
    return dict(
        count=len(values),
        median=float(np.median(values)),
        min=float(values.min()),
        max=float(values.max()),
        q25=float(np.quantile(values, 0.25)),
        q75=float(np.quantile(values, 0.75)),
    )


def compare_reports(baseline, current):
    def index(rows):
        result = {}
        for row in rows:
            key = row["task"], tuple(row["shape"]), row["dtype"]
            if key in result or not np.isfinite(row["median"]) or row["median"] <= 0:
                raise ValueError("Duplicate task or invalid median")
            result[key] = row
        return result

    base, new = index(baseline), index(current)
    if base.keys() != new.keys():
        raise ValueError("Mismatched benchmark workloads")
    return [
        dict(
            task=k[0],
            shape=list(k[1]),
            dtype=k[2],
            speedup=v["median"] / new[k]["median"],
        )
        for k, v in base.items()
    ]
