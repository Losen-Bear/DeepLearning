"""Rebuild G04 paired analyses from archived predictions only, with no inference or training."""
from pathlib import Path
import json, csv, base64, re
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/generalization'
PUBLIC = ROOT / 'experiments/clean-v1'
EXTERNAL = ROOT / 'experiments/external-v1/outputs'
SYMS = list('∈∉⊂⊆⊃⊇∃∄')
CODES = 'E1 E2 E3 E4 E5 E6 C1'.split()
SEEDS = [42,137,2026]
JOBS = [f'{code}_{s}' for code in CODES for s in SEEDS]
LABELS = ['公开','外测']
PAIRS = [('E2','E1'),('E3','E2'),('E4','E2'),('E5','E2'),('E6','E5'),('C1','E2'),('E6','C1')]


def load(domain):
    pub = domain == '公开'
    folder = PUBLIC/'results/public' if pub else EXTERNAL/'external'
    source = PUBLIC/'data/hasy8/hasy8.npz' if pub else EXTERNAL/'verified.npz'
    with np.load(source, allow_pickle=False) as z:
        images,y,ids = [z[k] for k in (['test_x','test_y','test_id'] if pub else ['images','labels','ids'])]
    assert len(set(ids)) == len(y) == (848 if pub else 80)
    labels = np.array(SYMS)[y].tolist()
    stats = json.loads((folder/'results.json').read_text(encoding='utf8'))
    pred,prob = [],[]
    for job in JOBS:
        with (folder/(job+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            rows = list(csv.DictReader(f))
        assert [r['id'] for r in rows] == ids.tolist() and [r['label'] for r in rows] == labels
        p = np.array([[float(r[k]) for k in SYMS] for r in rows])
        z = np.array([SYMS.index(r['prediction']) for r in rows])
        np.testing.assert_allclose(p.sum(1),1,atol=1e-7,rtol=0)
        np.testing.assert_allclose(p[np.arange(len(z)),z],p.max(1),atol=1e-8,rtol=0)
        code,seed=job.split('_')
        record=next(r for r in stats[code]['runs'] if r['seed']==int(seed))
        np.testing.assert_allclose(score(y,z)[:2],[record['accuracy'],record['macro_f1']],rtol=0,atol=1e-12)
        pred.append(z)
        prob.append(p)
    pred=np.array(pred)
    return dict(y=y,ids=ids.tolist(),images=images,pred=pred,prob=np.array(prob),wrong=pred!=y,stats=stats)


def score(y,pred):
    cm=np.bincount(y.astype(int)*8+pred,minlength=64).reshape(8,8)
    def macro(x):
        return np.mean(2*x.diagonal()/(x.sum(0)+x.sum(1)).clip(min=1e-12))
    eq=cm/cm.sum(1,keepdims=True)
    return np.array([cm.trace()/len(y),macro(cm),eq.trace()/8,macro(eq)])


def emit(path,header,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        for row in rows:
            w.writerow([round(float(x),8) if isinstance(x,(float,np.floating)) else x for x in row])


def compute():
    data={k:load(k) for k in LABELS}
    counts=[];pairs=[];writers=[];classes=[];cases=[];errors=[];cross=[];sensitivity=[];ledger=[]
    for domain,d in data.items():
        y,ids,wrong,pred,probs=[d[k] for k in ['y','ids','wrong','pred','prob']]
        groups=np.array([k[0] for k in ids])
        for j,code in enumerate(CODES):
            sel=slice(j*3,j*3+3)
            masks=wrong[sel]
            z=pred[sel]
            conf=probs[sel].max(2)
            scores=np.stack([score(y,v) for v in z])
            counts.append([domain,code,len(y),*scores.mean(0),*scores[:,:2].std(0,ddof=1),int(masks.sum()),
                           int(masks.any(0).sum()),int(masks.all(0).sum()),int((masks & (conf>=.9)).sum())])
            for i,s in enumerate(SYMS):
                cl=y==i
                classes.append([domain,code,s,int(cl.sum()),int(masks[:,cl].sum()),1-masks[:,cl].mean(),
                                d['stats'][code]['f1'][i]])
            if domain=='外测':
                for person in 'ABCDE':
                    sel2=groups==person
                    writers.append([person,code,*((~masks[:,sel2]).sum(1).tolist()),int(masks[:,sel2].any(0).sum())])
        if domain=='外测':
            for person in ['全部','A','B','C','D','E']:
                use=groups!=person
                a,b=[np.mean([score(y[use],pred[JOBS.index(f'{k}_{s}'),use]) for s in SEEDS],axis=0)
                     for k in ['E6','C1']]
                sensitivity.append(['未排除' if person=='全部' else person,int(use.sum()),a[1],b[1],
                                    100*(a[1]-b[1]),100*(a[0]-b[0])])
        for a,b in PAIRS:
            for seed in SEEDS:
                i,j=[JOBS.index(f'{k}_{seed}') for k in (a,b)]
                fix=~wrong[i]&wrong[j]
                lose=wrong[i]&~wrong[j]
                both=wrong[i]&wrong[j]
                delta=100*(score(y,pred[i])-score(y,pred[j]))
                pairs.append([domain,a,b,seed,int(fix.sum()),int(lose.sum()),int(both.sum()),
                              int((~wrong[i]&~wrong[j]).sum()),*delta[:2]])
                if (a,b)==('E6','C1'):
                    for t in np.flatnonzero(fix|lose):
                        cross.append([domain,seed,ids[t],SYMS[y[t]],'E6对' if fix[t] else 'C1对',
                                      SYMS[pred[j,t]],probs[j,t,y[t]],SYMS[pred[i,t]],probs[i,t,y[t]]])
        for t in sorted(np.flatnonzero(wrong.any(0)),key=lambda i:(-int(wrong[:,i].sum()),ids[i])):
            misses=np.flatnonzero(wrong[:,t])
            hist=Counter(SYMS[pred[j,t]] for j in misses)
            cases.append([domain,ids[t],SYMS[y[t]],len(misses),' / '.join(f'{k} × {v}' for k,v in hist.most_common()),
                          ' '.join(JOBS[j] for j in misses)])
            for j in misses:
                p=probs[j,t]
                errors.append([domain,ids[t],JOBS[j],SYMS[y[t]],SYMS[pred[j,t]],p.max(),p[y[t]],p.max()-p[y[t]]])
            ledger.append(dict(domain=domain,id=ids[t],label=SYMS[y[t]],errors=len(misses),
                          pixels=base64.b64encode(d['images'][t].tobytes()).decode(),
                          runs=[[int(pred[j,t]),*probs[j,t].tolist()] for j in range(21)]))
    assert len(errors)==554 and len(ledger)==79 and len(cross)==23
    tables={
      'models':('数据集 配置 图数 准确率 宏F1 等先验准确率 等先验宏F1 准确率样本标准差 宏F1样本标准差 错误次数 涉及图数 三种子均错图数 置信度至少90%的错误次数',counts),
      'pairs':('数据集 A B 种子 A对B错 A错B对 同错 同对 准确率差值pp 宏F1差值pp',pairs),
      'writers':('书写者 配置 种子42正确数 种子137正确数 种子2026正确数 涉及错图数',writers),
      'sensitivity':('排除书写者 保留张数 E6宏F1 C1宏F1 宏F1差值pp 准确率差值pp',sensitivity),
      'classes':('数据集 配置 真实类别 图数 三种子错误次数 平均召回率 平均F1',classes),
      'discordant':('数据集 种子 样本 真实标签 配对结果 C1预测 C1真类概率 E6预测 E6真类概率',cross),
      'cases':('数据集 样本 真实标签 误判次数 误判方向及次数 发生误判的组',cases),
      'errors':('数据集 样本 组号 真实标签 预测标签 预测概率 真类概率 预测与真类概率差',errors)}
    return data,tables,ledger


def render(data,tables):
    import atlas as a
    d=data['外测']
    def page(title,sub,tag,note):
        return a.page(title,sub,'G04    /    '+tag,'clean-v1  ·  external-v1     /     7 种配置 × 3 个种子',note)
    def tile(f,x,y,size,d,i):
        ax=f.add_axes([x,y,size,size*16/9])
        ax.imshow(d['images'][i],interpolation='nearest',cmap='Greys',vmin=0,vmax=255)
        ax.axis('off')
    f=page('双投影改善了哪些预测？','相同种子下比较 E6 与 C1。两者都有平移增强，E6 还加入行、列投影。','01   配对对照','单位为预测次数，同一张图可能出现多次')
    for z,domain in enumerate(LABELS):
        x=.04+.472*z
        rows=[r for r in tables['pairs'][1] if r[:3]==[domain,'E6','C1']]
        a.txt(f,x,.764,['公开测试    /    848 张','独立外测    /    80 张'][z],14,a.INK,True)
        a.txt(f,x+.445,.764,['宏 F1 差 −0.005 个百分点','宏 F1 差 +2.538 个百分点'][z],10.5,a.TEAL,True,'right')
        a.table(f,(x,.446,.447,.269),['种子','仅 E6 对','仅 C1 对','同错','同对'],
                [[r[3],*r[4:8]] for r in rows]+[['合计',*np.sum([r[4:8] for r in rows],axis=0)]],
                highlight=3,fs=10.4)
    a.txt(f,.041,.385,'外测中产生差异的 4 张图',13,a.INK,True)
    a.txt(f,.955,.385,'每张图下列出 C1 误判、E6 正确的种子',10.5,a.MUTED,False,'right')
    for i,key in enumerate(['B-10','C-10','D-10','D-16']):
        x=.04+.232*i
        r=[v for v in tables['discordant'][1] if v[0]=='外测' and v[2]==key]
        a.rect(f,x,.123,.22,.212,a.GREY)
        tile(f,x+.008,.157,.08,d,d['ids'].index(key))
        a.txt(f,x+.1,.29,key,12,a.INK,True)
        a.txt(f,x+.1,.232,'C1 '+r[0][5]+'   →   E6 '+r[0][7],11,a.TEAL,True)
        a.txt(f,x+.1,.17,'、'.join(str(v[1]) for v in r),10,a.MUTED)
    a.save(f,OUT/'01-paired')
    f=page('26 次误判集中在 9 张真实笔迹上','每格统计同一配置的 3 个随机种子。数字越大，误判越稳定。顶部三张合计 16 次，占 61.5%。','02   错误分布','输入为 24 × 24 灰度图，反色放大显示')
    rows=[v for v in tables['cases'][1] if v[0]=='外测']
    for i,head in enumerate(['输入','编号','真实 → 误判','次数',*CODES]):
        a.txt(f,[.074,.158,.285,.407,.504,.575,.646,.717,.788,.859,.93][i],.78,head,10.7,a.MUTED,True,'center')
    for i,(_,key,s,n,hist,_) in enumerate(rows):
        t=d['ids'].index(key)
        y=.742-i*.07
        a.rect(f,.04,y-.064,.922,.065,a.GREY if i%2==0 else 'white')
        tile(f,.057,y-.062,.034,d,t)
        for x,v in [(.158,key),(.285,s+'  →  '+hist[0]),(.407,str(n)+' / 21')]:
            a.txt(f,x,y-.032,v,11.5,a.INK,True,'center')
        for j,num in enumerate(d['wrong'][:,t].reshape(7,3).sum(1)):
            x=.504+.071*j
            a.rect(f,x-.033,y-.062,.066,.06,['#ecf2f4','#ffe2cb','#ed996e','#a43d23'][num])
            a.txt(f,x,y-.032,str(num),11,'white' if num==3 else a.INK if num else '#80909b',bool(num),'center')
    a.save(f,OUT/'02-errors')
    f=page('答对也有犹豫，答错也可能很自信','对比 E6 外测中最高类别概率最低的样本和两张全部模型都判错的公开样本。','03   输出概率','Softmax 概率只反映模型打分，不能当作可靠性保证')
    for j,(domain,key,job,detail) in enumerate([
            ('外测','D-16','E6_2026','这张图在 C1 同种子下被判为 ⊇。'),
            ('公开','v2-130572.png','E6_42','21 组都判为 ∉，应复核原始字形。'),
            ('公开','v2-126394.png','E6_42','21 组都判为 ⊂，中横不易辨认。')]):
        d=data[domain]; i=d['ids'].index(key); p=d['prob'][JOBS.index(job),i]; left=.04+.313*j
        a.rect(f,left,.125,.293,.65,a.GREY)
        a.txt(f,left+.016,.729,domain+'   /   '+key,12,a.INK,True)
        tile(f,left+.08,.445,.132,d,i)
        a.txt(f,left+.146,.406,job+'    ·    标签 '+SYMS[d['y'][i]],11,a.INK,True,'center')
        for h,k in enumerate(np.argsort(-p)[:2]):
            y=.338-.069*h
            color=a.TEAL if k==d['y'][i] else a.RED
            a.txt(f,left+.019,y,SYMS[k],14,color,True)
            a.rect(f,left+.048,y-.011,.136,.022,'#d7e4e9')
            a.rect(f,left+.048,y-.011,.136*p[k],.022,color)
            a.txt(f,left+.277,y,f'{p[k]:.4%}',10,color,True,'right')
        a.txt(f,left+.146,.18,detail,10,a.INK,False,'center')
    a.save(f,OUT/'03-confidence')


def offline(ledger):
    import markdown
    article=markdown.markdown((OUT/'README.md').read_text(encoding='utf8'),extensions=['tables'])
    article=article.replace('<table>','<div class="wrap"><table>').replace('</table>','</table></div>')
    article=re.sub(r'<h2>0([1-6])',lambda m:'<h2 id="s'+m[1]+'">0'+m[1],article)
    article=re.sub(r'<p><a href="G04-generalization.html".*?</p>',
                   '<div class="data"><a href="#gallery">逐图查错</a>'+
                   ''.join(f'<a download="{p.name}" href="{p.name}">{t}</a>' for p,t in
                           [(OUT/(key+'.csv'),name) for key,name in zip(
                               'models pairs classes writers sensitivity discordant cases errors'.split(),
                               '模型汇总 配对对照 逐类指标 按人统计 敏感性分析 E6与C1差异 79张错图 554次误判'.split())])+'</div>',article)
    for p in [*OUT.glob('*.csv'),*OUT.glob('*.png')]:
        mime='image/png' if p.suffix=='.png' else 'text/csv'
        url='data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode()
        if p.suffix=='.csv':
            article=article.replace(f'<a href="{p.name}"',f'<a download="{p.name}" href="{p.name}"')
        article=article.replace(f'src="{p.name}"',f'src="{url}"').replace(f'href="{p.name}"',f'href="{url}"')
    gallery="""<section id="gallery">
    <h2>逐图查错　/　79 张笔迹</h2>
    <p>选一张图，再点击右侧表格中任一预测，查看该模型的八类概率。绿色表示正确，橙色表示误判。样本按误判次数降序排列，未收录全部模型都判对的图片。</p>
    <div class="filters"><label>样本来源<select id="ds"><option value="外测">外测 9 张</option><option value="公开">公开 70 张</option></select></label>
    <label>样本编号<select id="pick"></select></label><button id="prev">上一张</button><button id="next">下一张</button></div>
    <div class="shortcuts" id="quick"></div>
    <div class="case"><div class="pane center"><h3 id="title"></h3><canvas id="ink" width="24" height="24" aria-label="模型输入像素"></canvas>
    <div class="small" id="err"></div><div class="small">24 × 24 · 反色放大</div></div>
    <div class="pane"><h3 id="run"></h3><div class="bars" id="bars"></div></div>
    <div class="pane"><h3>切换配置和种子</h3><div class="grid" id="grid"></div></div></div>
    <p id="hint"></p></section>"""
    article=article.replace('<h2 id="s4">',gallery+'<h2 id="s4">')
    template=(ROOT/'tools/generalization-template.html').read_text(encoding='utf8')
    page=template.replace('__ARTICLE__',article).replace('__CASES__',json.dumps(ledger,ensure_ascii=False,separators=(',',':')))
    (OUT/'G04-generalization.html').write_text(page,encoding='utf8',newline='\n')


def build():
    data,tables,ledger=compute()
    OUT.mkdir(parents=True,exist_ok=True)
    for name,(head,rows) in tables.items():
        emit(OUT/(name+'.csv'),head,rows)
    render(data,tables)
    offline(ledger)
    return ledger


if __name__=='__main__':
    build()
