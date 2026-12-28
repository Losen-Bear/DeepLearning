"""Reload every model, independently reconstruct public metrics and verify the split."""
import csv
import hashlib
import json
import numpy as np
from prepare import DATA, OUT, ROOT, SYMS, save
from train import NAMES, SEEDS, SymbolNet, load_data, load_weights, predict

def check(flag, detail):
    if not flag:
        raise ValueError(detail)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit():
    block = DATA/'hasy8.npz'
    digest = sha(block)
    raw = read(OUT/'data.json')
    images, names = set(), set()
    for group in ['train', 'val', 'test']:
        x, y, ids = load_data(group)
        check(np.bincount(y,minlength=8).tolist()==raw['counts'][group],group+' class counts')
        check(x.shape==(len(ids),1,24,24) and len(ids)==len(y),'shapes')
        check(0 <= np.min(x) <= np.max(x) <= 1,'range')
        for a, i in zip(x,ids):
            h = a.tobytes()
            check(i not in names and h not in images, f'duplicate {i}')
            names.add(i)
            images.add(h)
    vx,vy,_ = load_data('val')
    saved = read(OUT/'public/results.json')
    archive = {'data_sha256':digest,'unique_inputs':len(images),'verified_runs':{}}
    originals = [ROOT/'实验/train.py',ROOT/'内部检查/train-first.py']
    sources = {sha(p) for p in originals if p.is_file()}
    classes = np.asarray(SYMS)
    for code in NAMES:
        trials=[]
        for seed,r in zip(SEEDS,saved[code]['runs'],strict=True):
            item=f'{code}_{seed}'
            d=OUT/'runs'/item
            cfg = read(d/'config.json')
            log = read(d/'history.json')
            check(len(log)==cfg['epochs']==20 and cfg['verified'] and cfg['seed']==seed==r['seed'], item)
            check(cfg['input_sha256']==digest and cfg['train_sha256'] in sources, item+' provenance')
            best=max(log,key=lambda z:(z['val_f1'],-z['val_loss']))
            check(best['epoch']==cfg['best_epoch']==r['epoch'], item+' selection')
            net=SymbolNet(code,seed)
            load_weights(net,d/'best.npz')
            def independent(y_true,x_input):
                prob=predict(net,x_input)
                np.testing.assert_allclose(prob.sum(axis=1),1,atol=1e-9)
                top=prob.argmax(1)
                mat=np.zeros((8,8),dtype=int)
                for a,b in zip(y_true,top):
                    mat[a,b]+=1
                f1=[]
                for k in range(8):
                    p=mat[k,k]/max(1,mat[:,k].sum())
                    u=mat[k,k]/max(1,mat[k].sum())
                    f1.append(2*p*u/(p+u) if p+u else 0)
                return prob, top, mat, f1
            *_,vf=independent(vy,vx)
            np.testing.assert_allclose(np.mean(vf),best['val_f1'],rtol=0,atol=1e-10)
            prob,top,mat,f1=independent(y,x)
            np.testing.assert_array_equal(mat,r['cm'])
            np.testing.assert_allclose(f1,r['f1'],atol=1e-12)
            check(mat.trace()==r['correct'],item+' count')
            with (OUT/'public'/(item+'.csv')).open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            check([z['id'] for z in rows]==list(ids),item+' ids')
            check([z['label'] for z in rows]==list(classes[y]),item+' labels')
            check([z['prediction'] for z in rows]==list(classes[top]),item+' predictions')
            np.testing.assert_allclose([[float(z[k]) for k in SYMS] for z in rows],prob,atol=5.1e-8,rtol=0)
            trials.append([float(mat.trace()/len(y)),float(np.mean(f1))])
            archive['verified_runs'][item]=dict(best_epoch=best['epoch'],weights_sha256=sha(d/'best.npz'),
                                                 correct=int(mat.trace()),macro_f1=float(np.mean(f1)))
        for i,k in enumerate(['accuracy','macro_f1']):
            np.testing.assert_allclose(np.mean(trials,axis=0)[i],saved[code][k],atol=1e-12)
            np.testing.assert_allclose(np.std(trials,axis=0,ddof=1)[i],saved[code][k+'_sd'],atol=1e-12)
        print(code,'OK',flush=True)
    print('Public data, saved weights, per-image predictions and scores verified:',len(images),'images,',len(archive['verified_runs']),'runs.')
    save(OUT/'audit.json',archive)

if __name__=='__main__':
    audit()

