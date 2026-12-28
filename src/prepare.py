"""Download the author's official HASYv2 release. No extraction of arbitrary paths.
Source: Martin Thoma, https://zenodo.org/records/259444, https://arxiv.org/abs/1701.08380
Only the eight specified labels; the official fold-6 test membership is held fixed.
"""
from pathlib import Path
import collections, csv, hashlib, io, json, tarfile, urllib.request
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import os

# Use a separate workspace for reruns without replacing the reference weights.
WORK = Path(os.environ.get('INKMATH_WORKDIR') or ROOT).resolve()
DATA = WORK/'data'/'hasy8'
OUT = WORK/'results'
HANDWRITING = ROOT/'data'/'handwriting'
LOCAL = WORK/'outputs'
TAGS = [r'\in', r'\notin', r'\subset', r'\subseteq', r'\supset', r'\supseteq', r'\exists', r'\nexists']
SYMS = list('∈∉⊂⊆⊃⊇∃∄')
KEYS = 'in notin subset subseteq supset supseteq exists nexists'.split()
URL = 'https://zenodo.org/records/259444/files/HASYv2.tar.bz2?download=1'
MD5 = 'fddf23f36e24b5236f6b3a0880c778e3'

def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

def normalize(ink):
    """Foreground ink=255. Preserve aspect ratio and center the bounding box with two pixels of margin."""
    ink = np.asarray(ink, dtype='uint8')
    yy,xx=np.where(ink>32)
    if len(xx)<2: raise ValueError('blank input')
    tile=Image.fromarray(ink[yy.min():yy.max()+1,xx.min():xx.max()+1])
    sc=20/max(tile.size)
    w,h=(max(1,round(a*sc)) for a in tile.size)
    frame=Image.new('L',(24,24))
    frame.paste(tile.resize((w,h),Image.Resampling.LANCZOS),((24-w)//2,(24-h)//2))
    return np.array(frame)

def acquire():
    DATA.mkdir(exist_ok=True)
    path=DATA/'HASYv2.tar.bz2'
    if not path.exists():
        req=urllib.request.Request(URL,headers={'User-Agent':'Python/3 HASYv2 coursework'})
        with urllib.request.urlopen(req,timeout=90) as f:
            blob=f.read(40_000_000)
        if hashlib.md5(blob).hexdigest()!=MD5: raise ValueError('Zenodo checksum mismatch')
        path.write_bytes(blob)
    if hashlib.md5(path.read_bytes()).hexdigest()!=MD5: raise ValueError('Local archive differs from Zenodo')
    print('Official archive verified:',path.stat().st_size,flush=True)
    return path

def main():
    path=acquire()
    records={}; totals=collections.Counter()
    with tarfile.open(path,'r|bz2') as t:
        for ent in t:
            if ent.name not in ['classification-task/fold-6/train.csv','classification-task/fold-6/test.csv']: continue
            s=Path(ent.name).stem
            for row in csv.DictReader(io.StringIO(t.extractfile(ent).read().decode('utf8'))):
                if row['latex'] not in TAGS: continue
                k=Path(row['path']).name
                if k in records: raise ValueError('duplicate label record')
                records[k]=(s,TAGS.index(row['latex']))
                totals[s]+=1
            if len(totals)==2: break
    if totals!={'train':7631,'test':848}: raise ValueError(totals)
    print(totals,flush=True)
    pictures={}; bad=[]
    with tarfile.open(path,'r|bz2',bufsize=1<<18) as t:
        for ent in t:
            if not ent.name.startswith('hasy-data/'):continue
            k=ent.name.split('/')[-1]
            if k not in records: continue
            with Image.open(io.BytesIO(t.extractfile(ent).read())) as im:
                ink=255-np.array(im.convert('L'))
            if ink.shape!=(32,32) or ink.mean()>220: bad.append([k,'abnormal']);continue
            try: pictures[k]=normalize(ink)
            except ValueError: bad.append([k,'empty ink'])
    if len(pictures)+len(bad)!=len(records): raise ValueError('Missing images')
    # Prioritize official test. Screen all duplicates on the actual input, including cross-label conflicts.
    group=collections.defaultdict(list)
    for k in sorted(pictures):group[pictures[k].tobytes()].append(k)
    for g in group.values():
        if len({records[k][1] for k in g})>1:bad.extend([k,'conflicting labels'] for k in g)
        else:
            g.sort(key=lambda k:records[k][0]!='test')
            bad.extend([k,'repeated image'] for k in g[1:])
    removed={k for k,_ in bad}
    split={k:s for k,(s,c) in records.items() if k not in removed}
    rng=np.random.default_rng(20261226)
    for c in range(8):
        ks=sorted(k for k,s in split.items() if s=='train' and records[k][1]==c)
        for k in rng.permutation(ks)[:round(.1*len(ks))]:split[k]='val'
    blocks={}; counts={}
    for s in ('train','val','test'):
        ks=sorted(k for k,a in split.items() if a==s)
        x=np.stack([pictures[k] for k in ks])
        y=np.array([records[k][1] for k in ks],dtype=np.int64)
        blocks.update({s+'_x':x,s+'_y':y,s+'_id':ks})
        counts[s]=np.bincount(y,minlength=8).tolist()
    np.savez_compressed(DATA/'hasy8.npz',**blocks)
    with (DATA/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','symbol','class','source_fold6','split','excluded_reason'])
        reasons=dict(bad)
        for k,(s,c) in sorted(records.items()):w.writerow([k,SYMS[c],c,s,split.get(k,''),reasons.get(k,'')])
    stats=dict(source=URL,md5=MD5,labels=SYMS,fold=6,original=dict(totals),counts=counts,
               totals={s:sum(x) for s,x in counts.items()},removed=bad,seed=20261226)
    save(OUT/'data.json',stats)
    print(json.dumps(stats,ensure_ascii=False)[:1600])
if __name__=='__main__':main()
