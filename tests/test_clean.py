import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import clean


def test_final_decisions(tmp_path):
    out = tmp_path / "clean"
    data = clean.build(out)
    assert data["totals"] == {"train": 6854, "val": 764, "test": 848}
    assert data["counts"]["train"] == [1854, 1051, 624, 1276, 334, 327, 1137, 251]
    with pytest.raises(ValueError):
        clean.build(out)
    rows = json.loads(clean.DECISIONS.read_text("utf8"))["rows"]
    with (np.load(clean.SOURCE / "hasy8.npz") as before,
          np.load(out / "data/hasy8/hasy8.npz") as after):
        orig = dict(zip(before["train_id"], before["train_y"]))
        final = dict(zip(after["train_id"], after["train_y"]))
        assert orig.keys() - final.keys() == {r["id"] for r in rows if r["action"] == "drop"}
        changed = {k: v for k, v in final.items() if v != orig[k]}
        assert changed == {r["id"]: r["final_class"] for r in rows if r["action"] == "relabel"}
        kept = [k in final for k in before["train_id"]]
        for suffix in ("id", "x"):
            key = "train_" + suffix
            np.testing.assert_array_equal(before[key][kept], after[key])
        for key in before.files:
            if key.startswith(("test_", "val_")):
                np.testing.assert_array_equal(before[key], after[key])
