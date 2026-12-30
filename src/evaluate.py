"""Public fold report or one external evaluation. Never select by evaluation data."""
from train import *
import json, csv
from prepare import SYMS, LOCAL
def read(path):return json.loads(path.read_text(encoding='utf8'))
def evaluate(external=False, on_run=None):
    if external:
        from collect import INBOX, fingerprint, verify_pairs
        verify_pairs()
        if not (LOCAL/'verified.npz').exists():
            raise SystemExit('未找到已核对的自采数据。请先运行 src/collect.py。')
        with np.load(LOCAL/'verified.npz',allow_pickle=False) as z:
            if json.loads(str(z['inputs'])) != fingerprint(INBOX):
                raise SystemExit('收件已经变更，请先重新运行 src/collect.py 并检查明细。')
            x,y,ids=z['images'][:,None].astype(float)/255,z['labels'],z['ids']
        if set(y.tolist())!=set(range(8)):raise ValueError('Not all 8 classes are available')
    else:x,y,ids=load_data('test')
    name='external' if external else 'public'
    report=(LOCAL if external else OUT)/name
    report.mkdir(exist_ok=True,parents=True)
    results={}
    people=[]
    for code in NAMES:
        runs=[]
        for seed in SEEDS:
            d=OUT/'runs'/f'{code}_{seed}'
            cfg=read(d/'config.json')
            if not cfg.get('verified'):raise ValueError('Run incomplete')
            model=SymbolNet(code,seed)
            load_weights(model,d/'best.npz')
            probs=predict(model,x)
            np.testing.assert_allclose(probs.sum(1),1.,atol=1e-7)
            pred=probs.argmax(1)
            rank=metrics(y,probs)
            rank.update(seed=seed,epoch=cfg['best_epoch'],val_f1=cfg['best_val_f1'],seconds=read(d/'history.json')[-1]['seconds'])
            runs.append(rank)
            if external:
                for person in 'ABCDE':
                    chosen=np.char.startswith(ids,person+'-')
                    n=int(chosen.sum())
                    good=int((y[chosen]==pred[chosen]).sum())
                    people.append([code,seed,person,n,good,good/n if n else ''])
            with (report/f'{code}_{seed}.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f);w.writerow(['id','label','prediction','confidence',*SYMS])
                for a,l,h,p in zip(ids,y,pred,probs):
                    w.writerow([a,SYMS[l],SYMS[h],f'{p[h]:.7f}',*[f'{v:.8f}' for v in p]])
            if on_run is not None:
                on_run(f'{code}_{seed}', rank)
        item={'params':cfg['parameters'],'active':cfg['active'],'runs':runs}
        for key in ['accuracy','macro_f1','val_f1','seconds','f1','cm','pair_errors']:
            a=np.array([run[key] for run in runs])
            item[key]=a.mean(0).tolist()
            item[key+'_sd']=a.std(0,ddof=1).tolist()
        results[code]=item
        print(code,format(item['val_f1'],'.5f'),format(item['accuracy'],'.5f'),format(item['macro_f1'],'.5f'),[r['correct'] for r in runs])
    if external:
        with (report/'by-writer.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['编号','种子','书写人','有效数量','正确数','正确率'])
            w.writerows(people)
        save(report/'inputs.json',fingerprint(INBOX))
    save(report/'results.json',results)
    with (report/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['编号','结构','参数量','有效参数','平均验证宏F1','平均正确率','正确率标准差','平均宏F1','宏F1标准差','平均每次训练秒数'])
        for k,r in results.items():w.writerow([k,NAMES[k],r['params'],r['active'],*[round(r[n],6) for n in ['val_f1','accuracy','accuracy_sd','macro_f1','macro_f1_sd','seconds']]])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--external',action='store_true')
    evaluate(p.parse_args().external)
