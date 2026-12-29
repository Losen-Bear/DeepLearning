"""Read-only clean-v1 audit. Rebuild the split in a temporary folder and compare paired scores."""
import csv
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "experiments/clean-v1"

if __name__ == "__main__":
    os.environ["INKMATH_WORKDIR"] = str(RELEASE)

import audit
import clean
import numpy as np
from prepare import OUT, DATA, SYMS
from train import SEEDS, NAMES


def verify_split():
    with TemporaryDirectory() as tmp:
        work = Path(tmp) / "rebuilt"
        expected = clean.build(work)
        meta = audit.read(OUT / "data.json")
        audit.check(meta["cleaning"]["output_sha256"] == audit.sha(DATA / "hasy8.npz"), "NPZ digest")
        # Compression bytes can differ across platforms. Check the arrays themselves.
        expected["cleaning"]["output_sha256"] = meta["cleaning"]["output_sha256"]
        audit.check(expected == meta, "data.json")
        folder = work / "data/hasy8"
        audit.check(clean.read_csv(folder / "manifest.csv") == clean.read_csv(DATA / "manifest.csv"), "manifest")
        with np.load(folder / "hasy8.npz") as rebuilt, np.load(DATA / "hasy8.npz") as archived:
            audit.check(set(rebuilt.files) == set(archived.files), "NPZ keys")
            for k in rebuilt.files:
                np.testing.assert_array_equal(rebuilt[k], archived[k], strict=True)


def comparison():
    old = audit.read(ROOT / "results/public/results.json")
    new = audit.read(OUT / "public/results.json")
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(["配置", "种子", "首轮最佳轮", "重训最佳轮", "首轮正确数", "重训正确数", "错转对", "对转错",
                     "首轮准确率%", "重训准确率%", "准确率差值(百分点)", "首轮宏F1%", "重训宏F1%", "宏F1差值(百分点)",
                     *[SYMS[i]+SYMS[i+1]+"互判数变化" for i in range(0, 8, 2)]])
    summaries = clean.read_csv(OUT / "public/summary.csv")
    audit.check(len(summaries) == len(new) == len(NAMES), "summaries")
    for code, row in zip(NAMES, summaries, strict=True):
        stats = new[code]
        fields = ["val_f1", "accuracy", "accuracy_sd", "macro_f1", "macro_f1_sd", "seconds"]
        expected = [code, NAMES[code], stats["params"], stats["active"], *[round(stats[k], 6) for k in fields]]
        audit.check(list(row.values()) == list(map(str, expected)), code + " summary")
        for seed, a, b in zip(SEEDS, old[code]["runs"], stats["runs"], strict=True):
            job = f"{code}_{seed}"
            audit.check(a["seed"] == b["seed"] == seed and a["n"] == b["n"] == 848, job)
            rows = [clean.read_csv(folder / "public" / (job+".csv")) for folder in (ROOT/"results", OUT)]
            for x, y in zip(*rows, strict=True):
                audit.check((x["id"], x["label"]) == (y["id"], y["label"]), job+" alignment")
            right = []
            for records, run in zip(rows, (a, b)):
                ok = np.array([r["prediction"] == r["label"] for r in records])
                audit.check(len(ok) == 848 and ok.sum() == run["correct"], job+" counts")
                matrix = np.array(run["cm"])
                np.testing.assert_allclose([ok.mean(), np.mean(run["f1"])], [run["accuracy"], run["macro_f1"]])
                audit.check(run["pair_errors"] == [matrix[i,i+1]+matrix[i+1,i] for i in range(0,8,2)], job+" pair")
                right.append(ok)
            before, after = right
            metrics = [f"{100*v:.6f}" for k in ("accuracy", "macro_f1") for v in (a[k], b[k], b[k]-a[k])]
            writer.writerow([code, seed, a["epoch"], b["epoch"], a["correct"], b["correct"],
                             (~before & after).sum(), (before & ~after).sum(), *metrics,
                             *[y-x for x,y in zip(a["pair_errors"], b["pair_errors"], strict=True)]])
    return table.getvalue()


def verify():
    audit.check(OUT == RELEASE / "results", "Run as python -B src/verify_clean.py")
    verify_split()
    report = audit.audit()
    saved = audit.read(OUT / "audit.json")
    audit.check(report["unique_inputs"] == saved["unique_inputs"] == 8466 and
                report["data_sha256"] == saved["data_sha256"], "audit input")
    audit.check(report["verified_runs"].keys() == saved["verified_runs"].keys(), "audit runs")
    for job, record in report["verified_runs"].items():
        stored = saved["verified_runs"][job]
        np.testing.assert_allclose(record["macro_f1"], stored["macro_f1"], rtol=0, atol=1e-12)
        audit.check(all(record[k] == stored[k] for k in ("best_epoch","weights_sha256","correct")), job)
    audit.check(comparison().encode("utf-8-sig") == (OUT / "paired.csv").read_bytes(), "paired.csv")
    print("clean-v1: split, manifest, summary, weights and 21 paired comparisons verified.")


if __name__ == "__main__":
    verify()
