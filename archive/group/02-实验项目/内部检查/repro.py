from tempfile import TemporaryDirectory
from pathlib import Path
import os,shutil,subprocess,sys,zipfile
base=Path(__file__).resolve().parents[1]
env=os.environ.copy()
env.pop('PYTHONPATH',None)
env.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1")
with TemporaryDirectory() as tmp:
    d=Path(tmp)
    with zipfile.ZipFile(base/'第4组-技术复核包.zip') as f:
        assert not any(s.startswith(('已复核/','待复核/','数据/','成果/external/')) for s in f.namelist())
        f.extractall(d)
    (d/'数据').mkdir()
    shutil.copyfile(base/'数据/HASYv2.tar.bz2',d/'数据/HASYv2.tar.bz2')
    for script in ['check_math.py','prepare.py','audit.py','evaluate.py','figures.py']:
        p=subprocess.run([sys.executable,'-B','实验/'+script],cwd=d,env=env,encoding='utf8',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        print(script, p.returncode,p.stdout[-1300:] if p.returncode else p.stdout[-110:],flush=True)
        p.check_returncode()
    for rel in ['数据/manifest.csv','成果/audit.json','成果/public/summary.csv','成果/public/results.json']:
        assert (base/rel).read_bytes()==(d/rel).read_bytes(),rel
    print('Unpacked standalone technical review kit: raw archive to scores and charts verified. No inbox or simulated strokes in either kit.')

