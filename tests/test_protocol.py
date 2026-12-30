import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import collect
import review


def test_collection(tmp_path):
    collect.verify_pairs()
    expected = json.loads((ROOT / "results/handwriting/summary.json").read_text("utf8"))
    raw = expected.pop("raw_inputs")
    assert raw == collect.fingerprint(collect.HANDWRITING / "raw")
    summary = collect.assemble(data=ROOT / "data/hasy8", output=tmp_path)
    assert summary == expected
    assert summary["accepted"] == 80 and set(summary["counts"].values()) == {10}
    with np.load(tmp_path / "verified.npz", allow_pickle=False) as data:
        assert data["images"].shape == (80, 24, 24)
        assert len(set(data["ids"])) == 80
        assert np.bincount(data["labels"]).tolist() == [10] * 8


def test_pair_tampering(tmp_path):
    folder = tmp_path / "handwriting"
    shutil.copytree(collect.HANDWRITING, folder)
    p = folder / "raw/G04-A-raw.json"
    doc = json.loads(p.read_text("utf-8-sig"))
    doc["samples"][0]["strokes"][0][0][0] += 1
    p.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError, match="采集原件不符"):
        collect.verify_pairs(folder)


def test_wrong_reviewer():
    doc = json.loads((collect.INBOX / "G04-A-by-B.json").read_text("utf-8-sig"))
    with pytest.raises(ValueError, match="复核"):
        collect.parse(dict(doc, reviewer="A"))


def test_blind_tasks():
    _, tasks = review.review_tasks()
    assert [len(tasks[t]["items"]) for t in sorted(tasks)] == [6, 2, 4, 4, 12]
    for peer, task in tasks.items():
        assert all(set(item) == {"id", "raw", "x"} for item in task["items"])
        html = (review.ANNOTATION / "review" / f"G04-{peer}-独立复标.html").read_text("utf8")
        assert json.JSONDecoder().raw_decode(html.split("const TASK=", 1)[1])[0] == task


def test_docs_links():
    for p in [ROOT / "README.md", ROOT / "data/handwriting/README.md", ROOT / "tools/README.md",
              *ROOT.glob("experiments/**/README.md"), *ROOT.glob("docs/*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", p.read_text("utf8")):
            if not link.startswith(("https:", "http:", "#")):
                assert (p.parent / link.split("#")[0]).exists(), (p, link)
