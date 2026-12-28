"""Group 04 experimental pipeline. See README for AI assistance, references and fixed protocol.
Backbone after LeCun et al. (1998), handcrafted projections inspired by Gorgevik
and Cakmakov (2005). All differentiable layers and Adam use MiniDL 0.2.0.
No training program reads the external samples. Run evaluate.py separately.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,sys,time,platform,hashlib
from pathlib import Path
import numpy as np
from prepare import DATA,OUT,ROOT,save
sys.path.insert(0,str(ROOT/'MiniDL'))
from minidl import Tensor,no_grad,__version__
from minidl import nn, functional as F
from minidl.optim import Adam
from minidl.components.g20_checkpoint import save_weights, load_weights

NAMES={'E1':'MLP','E2':'CNN','E3':'CNN + Row','E4':'CNN + Col','E5':'CNN + Both','E6':'CNN + Both + Aug','C1':'CNN + Aug'}
SEEDS=[42,137,2026]
class SymbolNet(nn.Module):
    """Two masked projection slots make all paired CNN initializations identical."""
    def __init__(self,code,seed):
        super().__init__()
        if code not in NAMES: raise ValueError(code)
        self.code=code
        rng=np.random.default_rng(seed)
        if code=='E1':
            self.register_module('head',nn.Sequential(nn.Linear(576,32,rng=rng),nn.ReLU(),nn.Linear(32,8,rng=rng)))
        else:
            self.register_module('features',nn.Sequential(
                nn.Conv2d(1,8,3,rng=rng),nn.ReLU(),nn.MaxPool2d(),
                nn.Conv2d(8,16,3,rng=rng),nn.ReLU(),nn.MaxPool2d()))
            self.register_module('head',nn.Sequential(nn.Linear(304,64,rng=rng),nn.ReLU(),nn.Linear(64,8,rng=rng)))
    def forward(self,x):
        if not isinstance(x,Tensor):x=Tensor(x)
        n=x.shape[0]
        if self.code=='E1':return self.head(x.reshape(n,576))
        cnn=self.features(x).reshape(n,256)
        # G04 Reduction, Reshape and Join through MiniDL's public graph.
        row=x.mean(axis=3).reshape(n,24) if self.code in ('E3','E5','E6') else Tensor(np.zeros((n,24)))
        col=x.mean(axis=2).reshape(n,24) if self.code in ('E4','E5','E6') else Tensor(np.zeros((n,24)))
        return self.head(F.concat((cnn,row,col),axis=1))

def metrics(y,p):
    cm=np.bincount(8*y+p.argmax(1),minlength=64).reshape(8,8)
    diag=cm.diagonal()
    prec=diag/cm.sum(0).clip(1)
    rec=diag/cm.sum(1).clip(1)
    f=2*diag/(cm.sum(0)+cm.sum(1)).clip(1)
    errors=[int(cm[i,i+1]+cm[i+1,i]) for i in range(0,8,2)]
    return dict(n=len(y),correct=int(diag.sum()),accuracy=float(diag.sum()/len(y)),macro_f1=float(f.mean()),
        precision=prec.tolist(),recall=rec.tolist(),f1=f.tolist(),cm=cm.tolist(),pair_errors=errors)

def predict(model,x,size=64):
    model.eval()
    with no_grad():
        return np.vstack([F.softmax(model(x[i:i+size])).data for i in range(0,len(x),size)])

def load_data(name):
    with np.load(DATA/'hasy8.npz',allow_pickle=False) as z:
        return z[name+'_x'][:,None].astype(float)/255,z[name+'_y'],z[name+'_id']

def augment(b,rng):
    # Integer translations only. 2-pixel padding is enough for +/-1, no wraparound or mirroring.
    shifts=rng.integers(-1,2,(len(b),2))
    pad=np.pad(b,((0,0),(0,0),(1,1),(1,1)))
    return np.stack([a[:,1+dy:25+dy,1+dx:25+dx] for a,(dy,dx) in zip(pad,shifts)])

def fit(code,seed,epochs=20,batch=64,lr=.001,folder=None):
    folder=folder or OUT/'runs'/f'{code}_{seed}'
    folder.mkdir(exist_ok=False,parents=True)
    x,y,_=load_data('train')
    vx,vy,_=load_data('val')
    net=SymbolNet(code,seed)
    par=list(net.parameters())
    opt=Adam(par,lr=lr)
    order=np.random.default_rng(seed+1)
    aug=np.random.default_rng(seed+2)
    log=[]
    best=(-1.,-np.inf)
    t=time.perf_counter()
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    cfg=dict(code=code,model=NAMES[code],seed=seed,epochs=epochs,batch=batch,lr=lr,
          train_size=len(y),val_size=len(vy),optimizer='MiniDL Adam',criterion='cross entropy',
          select='max validation macro-F1; lower validation loss for ties',
          parameters=nn.count_parameters(net),active=nn.count_parameters(net)-{'E2':48,'C1':48,'E3':24,'E4':24}.get(code,0)*64,
          minidl=__version__,numpy=np.__version__,python=platform.python_version(),
          input_sha256=sha(DATA/'hasy8.npz'),train_sha256=sha(Path(__file__)))
    save(folder/'config.json',cfg)
    for epoch in range(1,epochs+1):
        net.train()
        idx=order.permutation(len(x))
        loss_sum=correct=0
        for j in range(0,len(x),batch):
            ids=idx[j:j+batch]
            xb,yb=x[ids],y[ids]
            if code in ('E6','C1'):xb=augment(xb,aug)
            opt.zero_grad()
            logits=net(xb)
            loss=F.cross_entropy(logits,yb)
            loss.backward()
            if any(p.grad is None or not np.isfinite(p.grad).all() for p in par):raise ArithmeticError('missing/nonfinite gradient')
            opt.step()
            loss_sum+=float(loss.data)*len(ids)
            correct+=int((logits.data.argmax(1)==yb).sum())
        probs=predict(net,vx)
        r=metrics(vy,probs)
        vl=float(-np.log(probs[np.arange(len(vy)),vy].clip(1e-300)).mean())
        rank=(r['macro_f1'],-vl)
        if rank>best:
            best=rank
            save_weights(net,folder/'best.npz')
            cfg['best_epoch']=epoch
            cfg['best_val_f1']=rank[0]
            cfg['best_val_loss']=vl
        line=dict(epoch=epoch,train_loss=loss_sum/len(y),train_acc=correct/len(y),val_loss=vl,val_acc=r['accuracy'],
                  val_f1=r['macro_f1'],seconds=round(time.perf_counter()-t,3))
        log.append(line)
        save(folder/'history.json',log)
        print(code,seed,epoch,round(line['val_f1'],4),line['seconds'],flush=True)
    load_weights(net,folder/'best.npz')
    restored=SymbolNet(code,seed)
    load_weights(restored,folder/'best.npz')
    np.testing.assert_array_equal(predict(net,vx[:10]),predict(restored,vx[:10]))
    if abs(metrics(vy,predict(restored,vx))['macro_f1']-cfg['best_val_f1'])>1e-10:raise ValueError('reload failed')
    cfg['verified']=True
    save(folder/'config.json',cfg)
    return cfg

def start(job):
    code,seed=job
    folder=OUT/'runs'/f'{code}_{seed}'
    if folder.exists():
        import json
        cfg=json.loads((folder/'config.json').read_text('utf8'))
        if cfg.get('verified'):return cfg
        raise RuntimeError('Check unfinished run: '+str(folder))
    return fit(code,seed)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--codes',nargs='+',default=list(NAMES),choices=list(NAMES))
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a=p.parse_args()
    jobs=[(code,s) for s in a.seeds for code in a.codes]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(start,jobs))
