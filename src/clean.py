"""Apply the group's final adjudications to a fresh workspace, preserving fold 6."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from prepare import ROOT, SYMS, WORK, save
from review import require

BATCH = "H6-94F7C3667A"
ARCHIVE = ROOT / "data" / "annotations" / BATCH
SOURCE = ROOT / "data" / "hasy8"
DECISIONS = ARCHIVE / "G04-训练集清洗决定.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_exports(rows, summary):
    def as_text(v):
        if v is None:
            return ""
        return str(v).lower() if isinstance(v, bool) else str(v)

    table = [{k: as_text(v) for k, v in row.items()} for row in rows]
    changes = [r for r in table if r["action"] != "keep"]
    require(table == read_csv(ARCHIVE / "G04-标注与清洗总表.csv"), "总表与 JSON 不一致")
    require(changes == read_csv(ARCHIVE / "G04-仅训练集变更.csv"), "变更表与 JSON 不一致")
    groups = [("全部", "全部", rows)]
    for field, name, values in (("original_label", "原始类别", SYMS),
                                ("pack", "初标包", [f"P{i:02}" for i in range(1, 6)])):
        groups.extend((name, v, [r for r in rows if r[field] == v]) for v in values)
    stats = read_csv(ARCHIVE / "G04-标注统计.csv")
    for (key, value, part), entry in zip(groups, stats, strict=True):
        n = len(part)
        agree = sum(r["match"] for r in part)
        unclear = sum(r["initial_label"] == "无法辨认" for r in part)
        reviewed = sum(bool(r["review_label"]) for r in part)
        counts = Counter(r["action"] for r in part)
        values = [n, agree, f"{100 * agree / n:.2f}%", unclear, n - agree - unclear,
                  n - agree, reviewed, 0, counts["keep"], counts["relabel"], counts["drop"]]
        require(list(entry.values()) == [key, value, *map(str, values)], f"统计不符 {value}")
        if key == "全部":
            fields = "total agree rate unclear other diff reviewed pending keep relabel drop"
            require(dict(zip(fields.split(), values)) == summary, "裁定摘要不一致")


def build(work):
    work = Path(work).resolve()
    require(work != ROOT and not work.exists(), "请设置 INKMATH_WORKDIR，指向尚不存在的新目录")
    doc = json.loads(DECISIONS.read_text("utf-8-sig"))
    source = SOURCE / "hasy8.npz"
    require(doc["schema"] == "G04.cleaning.1" and doc["batch"] == BATCH and
            doc["source"] == "HASYv2" and doc["fold"] == 6 and doc["source_split"] == "train"
            and doc["class_order"] == SYMS and doc["input_sha256"] == digest(source),
            "原始数据版本、批次或类别顺序不符")
    rows = doc["rows"]
    require(len(rows) == len({r["id"] for r in rows}) == len({r["blind_id"] for r in rows}) == 800,
            "抽检编号重复或缺失")
    check_exports(rows, doc["summary"])
    with np.load(source, allow_pickle=False) as z:
        arrays = dict(z)
    index = {s: i for i, s in enumerate(arrays["train_id"])}
    require(len(index) == len(arrays["train_id"]) == doc["train_size_before"], "训练集数量不符")
    manifest = read_csv(SOURCE / "manifest.csv")
    by_id = {m["id"]: m for m in manifest if m["split"] == "train"}
    require(set(by_id) == set(index), "清单与训练数组编号不符")
    data = json.loads((ROOT / "results/data.json").read_text("utf8"))
    keep = np.ones(len(index), dtype=bool)
    for r in rows:
        name, action, label = r["id"], r["action"], r["final_class"]
        require(name in index and r["split"] == "train" and r["batch"] == BATCH, name)
        i, m = index[name], by_id[name]
        old = int(arrays["train_y"][i])
        require(old == r["original_class"] == int(m["class"]) and
                SYMS[old] == m["symbol"] == r["original_label"], name)
        require(r["reason"].strip() and action in {"keep", "drop", "relabel"}, name)
        require(r["match"] == (r["initial_label"] == SYMS[old]), name)
        if r["match"]:
            require(action == "keep" and not r["review_label"], name)
        else:
            require(r["review_label"] in SYMS + ["无法辨认"] and r["decided_at"], name)
        if action == "drop":
            require(label is None and not r["final_label"], name)
            keep[i] = False
            m.update(split="", excluded_reason="manual_drop")
            data["removed"].append([name, "manual_drop"])
        else:
            require(type(label) is int and 0 <= label < len(SYMS)
                    and SYMS[label] == r["final_label"] and (label == old) == (action == "keep"), name)
            arrays["train_y"][i] = label
            m.update(symbol=SYMS[label], **{"class": str(label)})
    for suffix in ("id", "x", "y"):
        key = "train_" + suffix
        arrays[key] = arrays[key][keep]
    require(len(arrays["train_id"]) == doc["train_size_after"], "清洗后训练量不符")
    data["totals"]["train"] = int(keep.sum())
    data["counts"]["train"] = np.bincount(arrays["train_y"], minlength=8).tolist()
    data["cleaning"] = dict(batch=BATCH, decisions_sha256=digest(DECISIONS),
                            source_sha256=doc["input_sha256"], summary=doc["summary"])
    out = work / "data/hasy8"
    work.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True)
    np.savez_compressed(out / source.name, **arrays)
    with (out / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    with np.load(source) as original, np.load(out / source.name) as cleaned:
        for split in ("val", "test"):
            for suffix in ("id", "x", "y"):
                key = split + "_" + suffix
                np.testing.assert_array_equal(original[key], cleaned[key], strict=True)
    data["cleaning"]["output_sha256"] = digest(out / source.name)
    save(work / "results/data.json", data)
    return data


if __name__ == "__main__":
    print(build(WORK)["totals"])
