"""Only isolated temporary data; these artificial strokes test file handling, not accuracy."""
import copy, json, tempfile, sys
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'实验'))
import collect as co
import numpy as np

f=here/'synthetic-qa-only'/'G04-A-by-B.json'
doc=json.loads(f.read_text(encoding='utf8'))
w,s,entries=co.parse(doc)
assert w=='A' and entries[1]['reasons']==['无法辨认'] and entries[2]['reasons']==['与提示不一致']
assert len([e for e in entries if e['reasons']])==2
assert all(e['img'].shape==(24,24) and e['img'].max()>0 for e in entries)
def rejects(d):
    try:co.parse(d)
    except ValueError:return
    raise AssertionError('invalid document accepted')
for key,bad in [('reviewer','A'),('reviewer','C'),('kind','raw'),('session',''),('schema','unexpected'),('labels',doc['labels'][:-1]),('samples',[])]:
    rejects({**doc,key:bad})
for field,bad in [('strokes',[[[20,20],[20,30]]]),('strokes',[[[1200,0],[400,33]]]),('expected','supset'),('time',None),('slot',2)]:
    d=copy.deepcopy(doc);d['samples'][0][field]=bad;rejects(d)
with tempfile.TemporaryDirectory() as temp:
    data=Path(temp);inbox=data/'inputs';out=data/'out';inbox.mkdir()
    np.savez(data/'hasy8.npz',**{split+'_x':np.zeros((1,24,24),dtype='uint8') for split in ['train','test','val']})
    def assemble():
        with redirect_stdout(StringIO()):return co.assemble(inbox,data,out)
    def fail(t):
        try:assemble()
        except ValueError as e:
            assert t in str(e),str(e)
            return
        raise AssertionError('did not reject')
    fail('没有 JSON')
    rng=np.random.default_rng(14)
    for k,(a,b) in enumerate(co.RING.items()):
        d=copy.deepcopy(doc)
        d.update(writer=a,reviewer=b,session='qa-test-'+a.lower())
        for sample in d['samples']:
            sample['strokes']=[rng.integers(60,950,size=(8,2)).tolist()]
        if a!='A':d['labels']=[v['expected'] for v in d['samples']]
        (inbox/(a+'.json')).write_text(json.dumps(d),encoding='utf8')
        if k==0:fail('仍缺')
    assert assemble()['accepted']==78
    with np.load(data/'verified.npz',allow_pickle=False) as z:
        assert len(z['ids'])==78 and z['images'].shape==(78,24,24) and set(z['labels'])==set(range(8))
        assert json.loads(str(z['inputs']))==co.fingerprint(inbox)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b=p.chromium.launch(channel="chrome",headless=True)
        a=b.new_page(viewport={"width":360,"height":720})
        a.goto((out/'笔迹核对.html').as_uri())
        assert a.locator('article:visible').count()==80
        assert a.evaluate("Array.from(document.images).every(x=>x.complete && x.naturalWidth==24)")
        a.locator('#hold').check()
        assert a.locator('article:visible').count()==2
        assert a.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        b.close()
    # Only smoke-test the output schema. No test predictions leave this temporary folder.
    import evaluate as ev, csv
    def simulated_eval():
        saved=(ev.DATA,ev.OUT,co.INBOX,ev.read,ev.load_weights)
        try:
            ev.DATA,ev.OUT,co.INBOX=data,out,inbox
            # Read frozen weights and metadata from originals, redirect all writes to the temp folder.
            ev.read=lambda p:saved[3](saved[1]/p.relative_to(out))
            ev.load_weights=lambda model,p:saved[4](model,saved[1]/p.relative_to(out))
            with redirect_stdout(StringIO()):ev.evaluate(True)
        finally:ev.DATA,ev.OUT,co.INBOX,ev.read,ev.load_weights=saved
    simulated_eval()
    with (out/'external/by-writer.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.reader(f))
        assert len(rows)==106 and sum(int(a[3]) for a in rows[1:])==78*21
    assert len(list((out/'external').glob('*_*.csv')))==21
    d['samples'][0]['strokes']=d['samples'][1]['strokes']
    (inbox/'E.json').write_text(json.dumps(d),encoding='utf8')
    try:simulated_eval()
    except SystemExit as e:assert '收件已经变更' in str(e)
    else:raise AssertionError('stale input not detected')
    assert assemble()['accepted']==76
    (inbox/'copy.json').write_text(json.dumps(d),encoding='utf8')
    fail('重复')
print('OK: mobile export, ring, coordinates, order, time, missing and duplicate files, unclear/conflicting labels and identical pixels. Temporary predictions, per-writer counts and stale file checks passed. Test data discarded.')
