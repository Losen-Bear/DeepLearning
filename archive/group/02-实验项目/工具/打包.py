"""Create two group-only ZIP files. No incoming files, test fixtures or public training images."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from tempfile import TemporaryDirectory
import shutil
import re

base=Path(__file__).resolve().parents[1]
def bundle(name,files):
    path=base/(name+'.zip')
    with ZipFile(path,'w',ZIP_DEFLATED,compresslevel=7) as z:
        for origin,relative in sorted(files,key=lambda p:str(p[1])):
            z.write(origin,relative.as_posix())
    with ZipFile(path,'r') as z,TemporaryDirectory() as t:
        assert not z.testzip()
        assert len(z.namelist())==len(set(z.namelist()))==len(files)
        z.extractall(t)
        for source,relative in files:
            assert source.read_bytes()==(Path(t)/relative).read_bytes()
    print(name,'files',len(files),'bytes',path.stat().st_size)

def share():
    folder=base.parent/'01-组员资料'
    names=['00-可直接转发的群通知.txt','01-手机采集与同伴复核.pdf','02-项目方案与五人分工.pdf',
           '03-公开数据实验与答辩要点.pdf','G04-手写采集与复核.html','采集入口.png']
    assert (base/'采集站/dist/index.html').read_bytes()==(folder/names[4]).read_bytes()
    bundle('第4组-组员资料包',[(folder/f,Path(f)) for f in names])

def review():
    # Whitelist of nonpersonal files, independent of the state of the inbox.
    select=[base/f for f in ['README.md','requirements.txt','AI使用与人工复核记录.md',
                            'MiniDL/LICENSE','内部检查/train-first.py','成果/audit.json','成果/data.json']]
    select.extend((base/'实验').glob('*.py'))
    select.extend((base/'MiniDL/minidl').rglob('*.py'))
    select.extend((base/'成果/public').glob('*.csv'))
    select.append(base/'成果/public/results.json')
    for run in (base/'成果/runs').iterdir():
        if not re.fullmatch(r'(E[1-6]|C1)_(42|137|2026)',run.name):
            continue
        select.extend(run/f for f in ['config.json','history.json','best.npz'])
    select.extend(f for f in (base/'成果/图表').glob('*.png') if re.match(r'^(E[1-6]-|C1-|行列投影示意)',f.name))
    bundle("第4组-技术复核包",[(fp,fp.relative_to(base)) for fp in select])

if __name__=='__main__':
    import sys
    share()
    if '--share-only' not in sys.argv:
        review()

