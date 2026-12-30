"""Test the holdout workflow with artificial pixels and predictions only."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import collect
import evaluate
import external_session as session


@pytest.fixture
def staged(tmp_path, monkeypatch):
    results = tmp_path/"results"
    out = tmp_path/"outputs"
    out.mkdir()
    (results/"public").mkdir(parents=True)
    for item in ["public/results.json", "audit.json"]:
        shutil.copy2(session.RELEASE/"results"/item, results/item)
    shutil.copytree(session.RELEASE/"results/runs", results/"runs")
    summary = session.read(ROOT/"results/handwriting/summary.json")
    raw = summary.pop("raw_inputs")
    session.save(out/"收件情况.json", summary)
    (out/"收件核对.csv").write_text("synthetic test fixture", encoding="utf8")
    y = np.tile(np.arange(8), 10)
    ids = [f"{w}-{j:02}" for w in "ABCDE" for j in range(1,17)]
    np.savez(out/"verified.npz", labels=y, images=np.zeros((80,24,24),dtype=np.uint8),
             inputs=json.dumps(summary["inputs"]), ids=ids)
    session.save(tmp_path/"preview.json",dict(files=session.snapshot(tmp_path),raw=raw,
                 reviewed=summary["inputs"],protocol=session.PROTOCOL))
    monkeypatch.setattr(evaluate,"LOCAL",out)
    monkeypatch.setattr(evaluate,"OUT",results)
    monkeypatch.setattr(evaluate,"SymbolNet",lambda code,seed:(code,seed))
    monkeypatch.setattr(evaluate,"load_weights",lambda *args:None)

    def predictions(model,x):
        assert not x.any()
        result = y.copy()
        if model[0] == "E6":
            result[0] = 1
        return np.eye(8)[result]

    monkeypatch.setattr(evaluate,"predict",predictions)
    return session.digest(tmp_path/"preview.json")


def test_dry_run_and_confirmation(tmp_path,staged):
    session.verify_snapshot(tmp_path)
    assert not (tmp_path/"outputs/external").exists()
    with pytest.raises(ValueError,match="预览记录"):
        session.run_confirmed(tmp_path,"wrong")
    assert not (tmp_path/"locked.json").exists()
    (tmp_path/"results/runs/E2_42/best.npz").write_bytes(b"wrong")
    with pytest.raises(ValueError,match="有变动"):
        session.run_confirmed(tmp_path,staged)
    assert not (tmp_path/"locked.json").exists()


def test_full_mock_run(tmp_path,staged,monkeypatch):
    jobs=[]
    monkeypatch.setattr(session,"emit",lambda event,**kw:jobs.append(kw["job"]))
    session.run_confirmed(tmp_path,staged)
    session.check_complete(tmp_path)
    assert jobs==session.JOBS
    folder=tmp_path/"outputs/external"
    stats=session.read(folder/"results.json")
    assert stats["E6"]["accuracy"]==pytest.approx(79/80)
    assert stats["E6"]["cm"][0][1]==1 and stats["E6"]["cm"][1][0]==0
    assert stats["C1"]["macro_f1"]==pytest.approx(1)
    assert len(session.rows(folder/"by-writer.csv"))==105
    with pytest.raises(ValueError,match="禁止覆盖"):
        session.run_confirmed(tmp_path,staged)
    (folder/"E1_42.csv").write_text("missing",encoding="utf8")
    with pytest.raises(ValueError,match="被修改"):
        session.check_complete(tmp_path)
    with pytest.raises(ValueError,match="编号或标签"):
        session.validate_report(tmp_path)


def test_concurrent_lock(tmp_path,staged):
    session.save(tmp_path/"locked.json",dict(reason="another process"))
    with pytest.raises(FileExistsError):
        session.run_confirmed(tmp_path,staged)
    assert not (tmp_path/"outputs/external").exists()
