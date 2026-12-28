"""Rebuild the offline blind second-pass tasks using the coordinator's own template."""
import base64
from collections import Counter
import csv
import hashlib
import json
from prepare import ROOT, SYMS, LOCAL

ANNOTATION = ROOT / "tools" / "annotation"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def review_tasks():
    page = ANNOTATION / "汇总与清洗" / "G04-负责人汇总与清洗.html"
    payload = page.read_text("utf8").split("const TASK=", 1)[1]
    db, _ = json.JSONDecoder().raw_decode(payload)
    data = ROOT / "data" / "hasy8"
    require(hashlib.sha256((data / "hasy8.npz").read_bytes()).hexdigest() == db["sha"],
            "初标任务与训练数据版本不符")
    with (data / "manifest.csv").open(encoding="utf-8-sig") as f:
        train = {r["id"]: r["symbol"] for r in csv.DictReader(f) if r["split"] == "train"}
    bank = db["bank"]
    require(len({b["src"] for b in bank}) == len({b["id"] for b in bank}) == len(bank) == 800,
            "初标 ID 或来源有重复或缺失")
    require(Counter(b["orig"] for b in bank) == {s: 100 for s in SYMS}
            and all(train.get(b["src"]) == b["orig"] for b in bank), "训练来源或类别不符")
    template = base64.b64decode(db["template"]).decode("utf8")
    require(template.count("__TASK__") == 1, "模板异常")
    tasks = {}
    for index in range(1, 6):
        pack, peer = f"P{index:02}", f"R{index % 5 + 1:02}"
        doc = json.loads((ANNOTATION / "结果" / f"G04-{pack}-result.json").read_text("utf-8-sig"))
        require((doc["schema"], doc["kind"], doc["version"], doc["batch"], doc["pack"]) ==
                ("G04.hasymark.1", "result", "first", db["batch"], pack), pack)
        by_id = {r["id"]: r["label"] for r in doc["rows"]}
        rows = [b for b in bank if b["pack"] == pack]
        require(len(by_id) == len(doc["rows"]) == len(rows) == 160
                and set(by_id) == {b["id"] for b in rows}
                and set(by_id.values()) <= set(SYMS + ["无法辨认"]), pack + " 记录不完整")
        # Keep the same order and version string as reviewTask() in the HTML.
        items = [{k: b[k] for k in ("id", "raw", "x")} for b in rows if by_id[b["id"]] != b["orig"]]
        if items:
            version = "r1." + ".".join(item["id"] for item in items)
            tasks[peer] = dict(batch=db["batch"], pack=peer, version=version, items=items)
    return template, tasks


def export(folder):
    template, tasks = review_tasks()
    folder.mkdir(parents=True, exist_ok=True)
    for peer, task in sorted(tasks.items()):
        html = template.replace("__TASK__", json.dumps(task, ensure_ascii=False, separators=(",", ":")))
        (folder / f"G04-{peer}-独立复标.html").write_bytes(html.encode())
        print(peer, len(task["items"]), "张")


if __name__ == "__main__":
    export(LOCAL / "review")
