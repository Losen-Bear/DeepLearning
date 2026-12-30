"""Check that the published analysis follows the paired clean-v1 and holdout predictions."""
from pathlib import Path
import sys
import json
import base64

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import generalization as g


def test_case_report(tmp_path):
    data, tables, ledger = g.compute()
    html = (g.OUT/"G04-generalization.html").read_text(encoding="utf8")
    assert "const cases="+json.dumps(ledger, ensure_ascii=False, separators=(',',':')) in html
    for name,(header,rows) in tables.items():
        local = tmp_path/(name+'.csv')
        g.emit(local,header,rows)
        original = g.OUT/local.name
        assert local.read_text('utf-8-sig') == original.read_text('utf-8-sig')
        assert base64.b64encode(original.read_bytes()).decode() in html
    for path in g.OUT.glob("*.png"):
        assert base64.b64encode(path.read_bytes()).decode() in html
    for domain,n,count,unique in [('公开',848,528,70),('外测',80,26,9)]:
        wrong = data[domain]['wrong']
        assert int(wrong.sum())==count and int(wrong.any(0).sum())==unique
        assert all(sum(r[4:8])==n for r in tables['pairs'][1] if r[0]==domain)
    misses=[r for r in tables['discordant'][1] if r[0]=='外测']
    assert len(misses)==6 and {r[2] for r in misses}=={'B-10','C-10','D-10','D-16'}
    assert all(r[4]=='E6对' for r in misses)
