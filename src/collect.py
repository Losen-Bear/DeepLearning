"""Import the offline collector's five peer-reviewed files for a held-out pilot."""
from collections import Counter
from datetime import datetime
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw
from prepare import HANDWRITING, DATA, LOCAL, SYMS, KEYS, normalize, save

ORDER = list(range(8)) + [5, 2, 7, 0, 3, 6, 1, 4]
RING = dict(zip("ABCDE", "BCDEA"))
INBOX = HANDWRITING / "reviewed"


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def check_time(value):
    require(isinstance(value, str), "缺少时间")
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(t.tzinfo is not None, "时间缺少时区")


def rasterize(strokes):
    require(isinstance(strokes, list) and 1 <= len(strokes) <= 30, "笔画数无效")
    canvas = Image.new("L", (1001, 1001))
    pen = ImageDraw.Draw(canvas)
    length = 0.0
    for stroke in strokes:
        require(isinstance(stroke, list) and 1 <= len(stroke) <= 6000, "轨迹点数无效")
        points = []
        for p in stroke:
            require(isinstance(p, list) and len(p) == 2 and
                    all(type(q) is int and 0 <= q <= 1000 for q in p), "坐标超出 0–1000")
            if points:
                length += math.dist(points[-1], p)
            points.append(tuple(p))
        pen.line(points, fill=255, width=37, joint="curve")
        for x, y in points:
            pen.ellipse((x-18, y-18, x+18, y+18), fill=255)
    require(length >= 165, "有效轨迹过短")
    return normalize(canvas)


def parse(doc):
    require(isinstance(doc, dict) and doc.get("schema") == "inkmath-04/v1" and
            doc.get("kind") == "reviewed", "只接收完整的同伴复核 JSON")
    w, r = doc.get("writer"), doc.get("reviewer")
    require(isinstance(w, str) and w in RING and RING[w] == r, "请按 A→B→C→D→E→A 复核")
    sess = doc.get("session")
    require(isinstance(sess, str) and re.fullmatch(r"[a-z0-9-]{5,40}", sess), "会话编号错误")
    for key in ("saved", "reviewed"):
        check_time(doc.get(key))
    rows, labels = doc.get("samples"), doc.get("labels")
    require(all(isinstance(a, list) and len(a) == 16 for a in (rows, labels)), "需有 16 笔样本和 16 个标签")
    entries = []
    for i, (row, lab) in enumerate(zip(rows, labels)):
        c = ORDER[i]
        require(isinstance(row, dict) and type(row.get("slot")) is int and row["slot"] == i
                and row.get("expected") == KEYS[c], f"第 {i+1} 格的符号或顺序与题目不符")
        require(lab in KEYS + ["unclear"], f"第 {i+1} 格复核标签无效")
        check_time(row.get("time"))
        im = rasterize(row.get("strokes"))
        reasons = [] if lab == KEYS[c] else ["无法辨认" if lab == "unclear" else "与提示不一致"]
        entries.append(dict(id=f"{w}-{i+1:02}", writer=w, reviewer=r, target=c,
                            answer=SYMS[KEYS.index(lab)] if lab in KEYS else "无法辨认",
                            reasons=reasons, img=im))
    return w, sess, entries


def verify_pairs(folder=HANDWRITING):
    """Check that peer review preserved the exact data supplied by each writer."""
    raw, reviewed = folder / "raw", folder / "reviewed"
    expected = {f"G04-{w}-raw.json" for w in RING}
    peers = {f"G04-{w}-by-{r}.json" for w, r in RING.items()}
    for path, names in ((raw, expected), (reviewed, peers)):
        require({p.name for p in path.glob("*.json")} == names,
                f"{path.name} 需要五份指定文件，请移走备份或补齐缺失项")
    for w, r in RING.items():
        a = json.loads((raw / f"G04-{w}-raw.json").read_text("utf-8-sig"))
        b = json.loads((reviewed / f"G04-{w}-by-{r}.json").read_text("utf-8-sig"))
        require(a["kind"] == "raw" and a["writer"] == b["writer"] == w and
                b["reviewer"] == r, f"{w} 文件与编号不匹配")
        for key in ("schema", "session", "saved", "samples"):
            require(a[key] == b[key], f"{w} 复核文件与采集原件不符：{key}")


def fingerprint(folder):
    files = sorted(folder.glob("*.json"))
    require(files, "reviewed 文件夹内没有 JSON。收到文件后再运行，无需创建空文件。")
    result = {}
    for fp in files:
        require(fp.stat().st_size < 6_000_000, f"{fp.name} 文件异常大")
        result[fp.name] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return result


def assemble(inbox=INBOX, data=DATA, output=LOCAL):
    signatures = fingerprint(inbox)
    entries, writers, sessions = [], set(), set()
    for name in signatures:
        try:
            w, sess, batch = parse(json.loads((inbox/name).read_text(encoding="utf-8-sig")))
            require(w not in writers, f"书写者 {w} 重复，请只保留最新一份")
            require(sess not in sessions, "同一批笔迹被使用两次")
        except (ValueError, OverflowError, RecursionError) as err:
            raise ValueError(f"{name} — {err}") from err
        writers.add(w)
        sessions.add(sess)
        entries.extend(batch)
    entries.sort(key=lambda e: e["id"])
    with np.load(data/"hasy8.npz", allow_pickle=False) as bank:
        public = {a.tobytes() for part in ("train", "val", "test") for a in bank[part+"_x"]}
    counts = Counter(e["img"].tobytes() for e in entries)
    for e in entries:
        blob = e["img"].tobytes()
        if counts[blob] > 1:
            e["reasons"].append("组内像素重复")
        if blob in public:
            e["reasons"].append("与公开数据重复")
    output.mkdir(parents=True, exist_ok=True)
    with (output/"收件核对.csv").open("w", encoding="utf-8-sig", newline="") as f:
        log = csv.writer(f)
        log.writerow(["样本编号", "书写者", "复核人", "题目", "盲审标签", "处理", "原因"])
        for e in entries:
            log.writerow([e["id"], e["writer"], e["reviewer"], SYMS[e["target"]],
                          e["answer"], "隔离" if e["reasons"] else "通过", "、".join(e["reasons"])])
    kept = [e for e in entries if not e["reasons"]]
    missing = sorted(RING.keys() - writers)
    summary = dict(received=len(entries), missing=missing, accepted=len(kept),
                   agreement=sum(e["answer"] == SYMS[e["target"]] for e in entries)/len(entries),
                   counts=dict(Counter(SYMS[e["target"]] for e in kept)), inputs=signatures)
    from contact_sheet import contact_sheet
    contact_sheet(entries, summary, output)
    save(output/"收件情况.json", summary)
    print(f"收到 {len(entries)}，可用 {len(kept)}，提示与盲审一致率 {summary['agreement']:.2%}。请查看 outputs/笔迹核对.html 和 outputs/收件核对.csv")
    require(not missing, "仍缺书写者 " + "、".join(missing) + " 的复核文件")
    require(set(summary["counts"]) == set(SYMS), "有类别全部被隔离，请先核查原始文件")
    require(fingerprint(inbox) == signatures, "收件发生变化，请重新核对")
    tmp = output/"verified.pending.npz"
    np.savez_compressed(tmp, images=np.stack([e["img"] for e in kept]),
                        labels=np.array([e["target"] for e in kept], dtype=np.int64),
                        ids=[e["id"] for e in kept], inputs=json.dumps(signatures, sort_keys=True))
    tmp.replace(output/"verified.npz")
    print("已写入 outputs/verified.npz。正式评估前请再次确认教师要求和隔离明细。")
    return summary


if __name__ == "__main__":
    try:
        verify_pairs()
        assemble()
    except (OSError, ValueError) as err:
        sys.exit(f"收件未完成。{err}")
