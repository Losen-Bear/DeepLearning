"""Isolated G04 holdout. Preview never runs inference on the handwritten set."""
import csv
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "experiments/clean-v1"
ARCHIVE = ROOT / "experiments/external-v1"
WORK = ROOT / "workspaces/external-v1"
CODES = "E1 E2 E3 E4 E5 E6 C1".split()
SEEDS = (42, 137, 2026)
JOBS = [f"{c}_{s}" for c in CODES for s in SEEDS]
SYMBOLS = list("∈∉⊂⊆⊃⊇∃∄")
PROTOCOL = dict(version="clean-v1", primary="macro_f1", secondary="accuracy",
                seeds=list(SEEDS), models=CODES, writers=list("ABCDE"),
                samples=80, comparison="external - public (percentage points)",
                paired=["E5-E2", "C1-E2", "E6-C1"])


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, record):
    with path.open("x", encoding="utf8") as file:
        json.dump(record, file, ensure_ascii=False, indent=2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def emit(kind, **items):
    print("G04 " + json.dumps(dict(kind=kind, **items), ensure_ascii=False), flush=True)


def hashes(base, names):
    return {str(n): digest(base / n) for n in names}


def model_dir(base):
    """Published holdout shares the exact audited clean weights without copying them."""
    return RELEASE if base == ARCHIVE else base


def snapshot(base):
    inputs = ["outputs/verified.npz", "outputs/收件情况.json", "outputs/收件核对.csv"]
    paths = ["results/audit.json", "results/public/results.json"]
    paths += [f"results/runs/{job}/{file}" for job in JOBS
              for file in ("best.npz", "config.json", "history.json")]
    return hashes(base, inputs) | hashes(model_dir(base), paths)


def validate_inputs(base):
    import numpy as np
    summary = read(base / "outputs/收件情况.json")
    require(summary["received"] == summary["accepted"] == 80 and not summary["missing"]
            and summary["counts"] == dict.fromkeys(SYMBOLS, 10), "笔迹需五人各 16 张，每类 10 张")
    with np.load(base / "outputs/verified.npz", allow_pickle=False) as data:
        ids, y, images = data["ids"].tolist(), data["labels"], data["images"]
        require(ids == [f"{a}-{i:02}" for a in "ABCDE" for i in range(1, 17)]
                and images.shape == (80, 24, 24) and images.dtype == np.uint8
                and y.shape == (80,) and all(np.bincount(v).tolist() == [2]*8 for v in y.reshape(5, 16))
                and json.loads(str(data["inputs"])) == summary["inputs"], "样本顺序、类别或复核摘要异常")
    base = model_dir(base)
    audit = read(base / "results/audit.json")["verified_runs"]
    require(set(audit) == set(JOBS), "审计清单不含完整 21 组")
    for job in JOBS:
        folder = base / "results/runs" / job
        cfg = read(folder / "config.json")
        require(digest(folder / "best.npz") == audit[job]["weights_sha256"]
                and cfg["best_epoch"] == audit[job]["best_epoch"]
                and f"{cfg['code']}_{cfg['seed']}" == job and cfg["verified"], job+" 权重与审计不一致")


def prepare_preview(work):
    import collect
    import verify_clean
    require(not work.exists(), "该目录已有记录，请重新打开外测窗口查看。")
    emit("step", text="复算 848 张公开测试图和验证集，核对 21 份权重…")
    verify_clean.verify()
    work.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work.parent, prefix="preview-") as tmp:
        base = Path(tmp) / "batch"
        result = base / "results"
        shutil.copytree(RELEASE / "results/runs", result / "runs")
        (result / "public").mkdir()
        for p in ("public/results.json", "audit.json"):
            shutil.copy2(RELEASE / "results" / p, result / p)
        emit("step", text="核对 5 对采集与复核记录，检查重复笔迹…")
        collect.verify_pairs()
        reference = read(ROOT / "results/handwriting/summary.json")
        raw = reference.pop("raw_inputs")
        require(raw == collect.fingerprint(collect.HANDWRITING / "raw"), "原始采集文件有变动")
        info = collect.assemble(data=ROOT / "data/hasy8", output=base / "outputs")
        require(info == reference, "复核文件或笔迹统计与归档不一致")
        validate_inputs(base)
        save(base / "preview.json", dict(protocol=PROTOCOL, files=snapshot(base), raw=raw,
                                          reviewed=info["inputs"], created=now()))
        base.rename(work)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def verify_snapshot(work):
    preview = read(work / "preview.json")
    require(preview["protocol"] == PROTOCOL and preview["files"] == snapshot(work),
            "已核验的权重、样本或对照数据有变动，请检查外测目录。")
    validate_inputs(work)
    return preview


def validate_report(work):
    """Rebuild all 21 external confusion matrices from the saved per-image predictions."""
    import numpy as np
    out = work / "outputs/external"
    stats = read(out / "results.json")
    require(set(stats) == set(CODES), "模型清单不完整")
    with np.load(work / "outputs/verified.npz", allow_pickle=False) as z:
        ids, y = z["ids"].tolist(), z["labels"]
        require(read(out / "inputs.json") == json.loads(str(z["inputs"])), "收件摘要不符")
    people = rows(out / "by-writer.csv")
    require(len(people) == 105, "按人统计缺失")
    by_person = {(r["编号"], int(r["种子"]), r["书写人"]): r for r in people}
    labels = [SYMBOLS[i] for i in y]
    for code in CODES:
        for seed, run in zip(SEEDS, stats[code]["runs"], strict=True):
            job = f"{code}_{seed}"
            records = rows(out / (job + ".csv"))
            require([r["id"] for r in records] == ids and [r["label"] for r in records] == labels
                    and run["seed"] == seed and run["n"] == 80, job+" 编号或标签不匹配")
            pred = np.array([SYMBOLS.index(r["prediction"]) for r in records])
            prob = np.array([[float(r[k]) for k in SYMBOLS] for r in records])
            conf = np.array([float(r["confidence"]) for r in records])
            require(np.all((prob >= 0) & (prob <= 1)), job+" 概率超界")
            np.testing.assert_allclose(prob.sum(1), 1, atol=1e-7, rtol=0)
            np.testing.assert_allclose(prob[np.arange(80), pred], prob.max(1), atol=1e-8, rtol=0)
            np.testing.assert_allclose(prob.max(1), conf, atol=6e-8, rtol=0)
            cm = np.bincount(8*y + pred, minlength=64).reshape(8, 8)
            f1 = 2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
            np.testing.assert_array_equal(cm, run["cm"])
            np.testing.assert_allclose(run["f1"], f1)
            np.testing.assert_allclose([run["correct"], run["accuracy"], run["macro_f1"]],
                                       [cm.trace(), cm.trace()/80, f1.mean()])
            for person, mask in zip("ABCDE", (pred == y).reshape(5, 16), strict=True):
                r = by_person[code, seed, person]
                require(int(r["有效数量"]) == 16 and int(r["正确数"]) == mask.sum()
                        and float(r["正确率"]) == mask.mean(), job+" 按人统计异常")
        for metric in ("macro_f1", "accuracy", "f1", "cm"):
            values = [r[metric] for r in stats[code]["runs"]]
            np.testing.assert_allclose(stats[code][metric], np.mean(values, axis=0))
            np.testing.assert_allclose(stats[code][metric+"_sd"], np.std(values, axis=0, ddof=1))


def report_hashes(work):
    return hashes(work / "outputs/external", ["results.json", "inputs.json", "by-writer.csv",
                                             "summary.csv", *[j+".csv" for j in JOBS]])


def run_confirmed(work, expected):
    import collect
    import evaluate
    require(evaluate.LOCAL == work / "outputs", "外测路径不匹配")
    preview = verify_snapshot(work)
    require(digest(work / "preview.json") == expected, "预览记录已更改，请重新打开面板")
    collect.verify_pairs()
    require(collect.fingerprint(collect.INBOX) == preview["reviewed"] and
            collect.fingerprint(collect.HANDWRITING / "raw") == preview["raw"], "笔迹原件发生变化")
    require(not (work / "outputs/external").exists(), "已有外测输出，禁止覆盖")
    # Exclusive creation blocks double clicks and concurrent panel instances.
    save(work / "locked.json", dict(confirmed=now(), preview_sha256=expected, **preview))
    evaluate.evaluate(external=True, on_run=lambda job, r: emit(
        "prediction", job=job, accuracy=r["accuracy"], f1=r["macro_f1"]))
    verify_snapshot(work)
    validate_report(work)
    save(work / "complete.json", dict(finished=now(), files=report_hashes(work)))


def check_complete(work):
    require(read(work / "complete.json")["files"] == report_hashes(work), "外测文件缺失或被修改")
    require(read(work / "locked.json")["preview_sha256"] == digest(work / "preview.json"),
            "预览版本与锁定时不一致")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preview", "run", "export"])
    parser.add_argument("--confirmed")
    args = parser.parse_args()
    os.environ["INKMATH_WORKDIR"] = str(RELEASE if args.action == "preview" else WORK)
    if args.action == "preview":
        prepare_preview(WORK)
    elif args.action == "run":
        require(args.confirmed, "请先在面板核对笔迹并确认外测")
        run_confirmed(WORK, args.confirmed)
    else:
        verify_snapshot(WORK)
        check_complete(WORK)
        from external_figures import export
        export(WORK, emit)
