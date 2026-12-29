"""Build the G04 figure archive from saved records. No training or external evaluation."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import warnings
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "atlas"
VERSIONS = {"first": ROOT, "clean": ROOT / "experiments/clean-v1"}
TITLES = {"first": "首轮", "clean": "清洗后"}
MODELS = dict(zip("E1 E2 E3 E4 E5 E6 C1".split(),
                  ["MLP", "基础 CNN", "CNN + 行投影", "CNN + 列投影", "CNN + 双投影",
                   "CNN + 双投影 + 平移", "CNN + 平移"]))
SEEDS = [42, 137, 2026]
SYM = list("∈∉⊂⊆⊃⊇∃∄")
INK, MUTED, GREY, LINE = "#102C40", "#496375", "#F2F6F8", "#D7E2E8"
TEAL, BLUE, RED, GOLD = "#00776A", "#345AA5", "#B9432F", "#A96109"
FONTS = {f.name for f in font_manager.fontManager.ttflist}
CJK = next((f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"] if f in FONTS), None)
if not CJK and "--check" not in sys.argv:
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK SC to render Chinese labels.")
mpl.rcParams.update({"font.family": ["DejaVu Sans", CJK or "DejaVu Sans"], "text.color": INK,
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "axes.edgecolor": LINE, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "svg.fonttype": "path", "svg.hashsalt": "G04-v1"})
warnings.filterwarnings("error", message="Glyph .* missing from font.*")
CMAP = LinearSegmentedColormap.from_list("g04", ["#F1F6F8", "#82D2C2", "#006359"])
X = np.arange(1, 21)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def records(v):
    folder = VERSIONS[v]
    target = folder / "results"
    stats = read(target/"public/results.json")
    meta = read(target/"data.json")
    checks = read(target/"audit.json")
    block = folder / "data/hasy8/hasy8.npz"
    assert sha(block) == checks["data_sha256"] and meta["labels"] == SYM
    with np.load(block, allow_pickle=False) as bank:
        test, ids, y = [bank["test_"+k] for k in ["x", "id", "y"]]
    assert len(ids) == 848 and set(stats) == set(MODELS)
    for code in MODELS:
        for seed, run in zip(SEEDS, stats[code]["runs"], strict=True):
            job = f"{code}_{seed}"
            base = target/"runs"/job
            h, cfg = read(base/"history.json"), read(base/"config.json")
            audit = checks["verified_runs"][job]
            assert [r["epoch"] for r in h] == X.tolist()
            assert cfg["verified"] and run["seed"] == cfg["seed"] == seed and cfg["code"] == code
            assert audit["weights_sha256"] == sha(base/"best.npz")
            assert cfg["input_sha256"] == checks["data_sha256"]
            best = max(h, key=lambda x: (x["val_f1"], -x["val_loss"]))
            assert best["epoch"] == cfg["best_epoch"] == run["epoch"] == audit["best_epoch"]
            assert abs(best["val_f1"]-run["val_f1"]) < 1e-10
            series = {k: np.array([e[k] for e in h]) for k in h[0]}
            assert all(np.isfinite(col).all() for col in series.values())
            assert np.all(np.diff(series["seconds"]) >= 0)
            with (target/f"public/{job}.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            assert [r["id"] for r in rows] == ids.tolist()
            assert [r["label"] for r in rows] == [SYM[i] for i in y]
            prob = np.array([[float(r[k]) for k in SYM] for r in rows])
            pred = np.array([SYM.index(r["prediction"]) for r in rows])
            conf = np.array([float(r["confidence"]) for r in rows])
            np.testing.assert_allclose(prob.sum(1), 1, atol=5e-8, rtol=0)
            np.testing.assert_allclose(conf, prob.max(1), atol=6e-8, rtol=0)
            np.testing.assert_allclose(prob[np.arange(848), pred], prob.max(1), atol=1e-8)
            cm = np.bincount(8*y.astype(int)+pred, minlength=64).reshape(8,8)
            np.testing.assert_array_equal(cm, run["cm"])
            assert cm.trace() == run["correct"] == audit["correct"]
            p, r = cm.sum(0), cm.sum(1)
            for key, scores in [("precision", cm.diagonal()/p.clip(1)), ("recall", cm.diagonal()/r),
                                ("f1", 2*cm.diagonal()/(p+r))]:
                np.testing.assert_allclose(run[key], scores, atol=1e-12)
            np.testing.assert_allclose([run["accuracy"],run["macro_f1"]], [cm.trace()/848, np.mean(run["f1"])])
            yield dict(version=v, job=job, code=code, seed=seed, cfg=cfg, log=series, run=run,
                       rows=rows, prob=prob, pred=pred, y=y, images=test, folder=base, audit=audit)


def txt(fig, x, y, text, size=11, color=INK, bold=False, ha="left", **kw):
    return fig.text(x, y, str(text), fontsize=size, color=color, fontweight="bold" if bold else "normal",
                    ha=ha, va="center", **kw)


def rect(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=color,edgecolor="none",zorder=-2))


def page(title, subtitle, tag, source, note):
    f = Figure(figsize=(40/3,7.5),dpi=180,facecolor="white")
    rect(f,.041,.843,.005,.11,TEAL)
    txt(f,.059,.921,title,21,INK,True)
    txt(f,.059,.859,subtitle,11,MUTED)
    txt(f,.96,.923,tag,12,TEAL,True,"right")
    rect(f,.04,.078,.92,.0018,LINE)
    txt(f,.04,.043,source,8.6,MUTED)
    txt(f,.96,.043,note,9,TEAL,True,"right")
    return f


def save(f, path, vector=False):
    dest = OUT / (str(path)+".png")
    dest.parent.mkdir(parents=True,exist_ok=True)
    f.savefig(dest, dpi=180, metadata={"Software":"G04 / MiniDL"},pil_kwargs={"compress_level":5})
    if vector:
        f.savefig(dest.with_suffix(".svg"),metadata={"Date":None,"Creator":"G04 / MiniDL"})
    f.clear()


def sheet(d,title,sub,source,tag):
    root = (VERSIONS[d["version"]]/"results").relative_to(ROOT).as_posix()
    return page(title, sub, f'{TITLES[d["version"]]}   /   {d["job"]}',
                f'G04    /    {root}/{source}',tag)


def table(f, box, headers, rows, widths=None, highlight=None, fs=10.7, special=None):
    x,y,w,h = box
    widths = np.array(widths if widths else [1]*len(headers),float)
    widths *= w/widths.sum()
    centers = x+np.cumsum(widths)-widths/2
    dy = h/(len(rows)+1.25)
    rect(f,x,y+h-1.25*dy,w,1.25*dy,INK)
    for u,t in zip(centers,headers,strict=True):
        txt(f,u,y+h-.625*dy,t,fs,"white",True,"center")
    for i,row in enumerate(rows):
        z = y+h-(2.25+i)*dy
        on = i==highlight
        rect(f,x,z,w,dy,"#D2F1E9" if on else GREY if i%2==0 else "white")
        if on:
            rect(f,x,z,.004,dy,TEAL)
        for j,(u,t) in enumerate(zip(centers,row,strict=True)):
            color = special(i,j) if special else TEAL if on else INK
            txt(f,u,z+.5*dy,t,fs,color,on or j==0,"center")


def axes(f,box,title,detail="",pct=False):
    x,y,w,h=box
    a=f.add_axes(box)
    txt(f,x,y+h+.045,title,12.3,INK,True)
    txt(f,x+w,y+h+.045,detail,10.4,MUTED,False,"right")
    a.grid(axis="y",lw=.7,color=LINE)
    a.set_axisbelow(True)
    a.set_xlim(.7,20.3)
    a.set_xticks([1,5,10,15,20])
    a.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if pct:
        a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    a.tick_params(labelsize=9.3,pad=4)
    return a


def trend(a,vals,color,style="-"):
    a.plot(X,vals,lw=1.9,ls=style,color=color,marker="o",markersize=3.3,clip_on=False)


def curve(d):
    c,h,r = d["cfg"],d["log"],d["run"]
    k = c["best_epoch"]
    sub=(f'{MODELS[d["code"]]}    /    {c["train_size"]:,} 张训练图    /    764 张验证图    /    Adam   ·   lr = 0.001   ·   batch = 64    /    横轴为轮次')
    f=sheet(d,"训练与验证曲线",sub,f'runs/{d["job"]}/history.json   +   config.json',f'最佳轮 {k:02d}   /   验证宏 F1  {r["val_f1"]:.3%}')
    for i,(key,title) in enumerate([("loss","交叉熵损失"),("acc","分类准确率"),("f1","验证宏 F1"),("seconds","累计训练耗时")]):
        x=.097+.471*(i%2)
        a=axes(f,[x,.535 if i<2 else .146,.382,.214],title,
               "蓝线 训练集    绿线 验证集" if i<2 else f'最优 {r["val_f1"]:.3%}' if i==2 else f'合计 {h["seconds"][-1]:.3f} 秒', i in (1,2))
        a.axvline(k,color=GOLD,lw=1.3,ls="--")
        if i<2:
            trend(a,h["train_"+key],BLUE)
            trend(a,h["val_"+key],TEAL)
        elif i==2:
            trend(a,h["val_f1"],TEAL)
            a.scatter(k,r["val_f1"],s=64,zorder=5,color=GOLD,edgecolor="white")
        else:
            trend(a,h["seconds"],BLUE)
        if i in (0,3):
            a.set_ylim(bottom=0)
    txt(f,.097,.102,"金色虚线标记选中轮次。验证宏 F1 相同时，优先保存验证损失更低的权重。",9.3,MUTED)
    save(f,f'{d["version"]}/{d["job"]}/01-curves')


def epochs(d):
    c,h=d["cfg"],d["log"]
    sub=(f'训练损失和准确率按样本加权    /    耗时单位为秒    /    浅绿色标记第 {c["best_epoch"]} 轮    /    Python {c["python"]}    ·    NumPy {c["numpy"]}')
    f=sheet(d,"20 轮训练记录",sub,f'runs/{d["job"]}/history.json',f'权重 SHA-256 前 12 位   {d["audit"]["weights_sha256"][:12]}')
    elapsed=np.diff(h["seconds"],prepend=0)
    rows=[[f'{i+1:02d}',f'{h["train_loss"][i]:.6f}',f'{h["val_loss"][i]:.6f}',
           f'{h["train_acc"][i]:.4%}',f'{h["val_acc"][i]:.4%}',f'{h["val_f1"][i]:.4%}',
           f'{elapsed[i]:.3f}',f'{h["seconds"][i]:.3f}'] for i in range(20)]
    table(f,(.041,.108,.918,.69),["轮次","训练损失","验证损失","训练准确率","验证准确率","验证宏 F1","单轮耗时¹","累计耗时"],rows,
          [.6,1,1,1,1,1,.9,.9],c["best_epoch"]-1,10.2)
    txt(f,.96,.86,"¹ 累计耗时之差，首轮从零起算。",9.1,MUTED,False,"right")
    save(f,f'{d["version"]}/{d["job"]}/02-epochs')


def evaluation(d):
    r=d["run"]
    cm=np.array(r["cm"])
    f=sheet(d,"公开测试集表现",f'第 {r["epoch"]} 轮权重    /    答对 {r["correct"]} 张，共 848 张    /    准确率 {r["accuracy"]:.3%}    /    宏 F1 {r["macro_f1"]:.3%}',
            f'public/results.json   +   public/{d["job"]}.csv',"混淆矩阵按行着色   /   格内为张数")
    txt(f,.043,.768,"混淆矩阵",13,INK,True)
    txt(f,.421,.768,"行是真实类别，列是预测类别",10,MUTED,False,"right")
    a=f.add_axes([.065,.109,.35,.594])
    a.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap=CMAP,aspect="auto")
    a.set_xticks(range(8),SYM,fontsize=13)
    a.set_yticks(range(8),SYM,fontsize=13)
    a.xaxis.tick_top()
    a.set_xticks(np.arange(.5,7.6),minor=True)
    a.set_yticks(np.arange(.5,7.6),minor=True)
    a.tick_params(which="both",length=0)
    a.grid(which="minor",lw=1.4,color="white")
    for (i,j),v in np.ndenumerate(cm):
        a.text(j,i,str(v),ha="center",va="center",fontsize=11.4,color="white" if i==j else RED if v else "#A2B6BF",weight="bold" if v else "normal")
    rows=[[s,int(cm[i].sum()),*[f"{r[k][i]:.2%}" for k in ("precision","recall","f1")]] for i,s in enumerate(SYM)]
    table(f,(.473,.294,.485,.489),["类别","样本数","精确率","召回率","F1"],rows,[.7,.8,1,1,1],fs=10.7)
    txt(f,.477,.24,"四对符号的双向误判数",11,INK,True)
    rest=848-r["correct"]-sum(r["pair_errors"])
    for i,(label,n) in enumerate(zip(["∈ ↔ ∉","⊂ ↔ ⊆","⊃ ↔ ⊇","∃ ↔ ∄","跨对"],r["pair_errors"]+[rest])):
        txt(f,.515+.099*i,.19,label,11,MUTED,False,"center")
        txt(f,.515+.099*i,.133,n,15,TEAL,True,"center")
    save(f,f'{d["version"]}/{d["job"]}/03-test')

def mistakes(d):
    idx=np.flatnonzero(d["pred"] != d["y"])
    f=sheet(d,f"全部错例    /    {len(idx)} 张", "真实类别 → 预测类别    /    百分数为预测类别的置信度    /    下方编号对应公开预测表中的图像 ID",
            f'public/{d["job"]}.csv   +   HASYv2 fold 6   ·   Martin Thoma',"公开测试图   /   按预测表原顺序排列")
    cols=6 if len(idx)<=24 else 8 if len(idx)<=40 else 9
    rows=math.ceil(len(idx)/cols)
    w,h=.924/cols,min(.705/rows,.195)
    for t,i in enumerate(idx):
        row=d["rows"][i]
        x=.038+(t%cols)*w
        y=.802-(t//cols+1)*h
        rect(f,x+.002,y+.005,w-.005,h-.01,GREY)
        side=min(.041,w*.36,h*.46)
        a=f.add_axes([x+.005,y+(h-side*16/9)/2,side,side*16/9])
        a.imshow(d["images"][i],vmin=0,vmax=255,interpolation="nearest",cmap="Greys")
        a.axis("off")
        center=x+side+(w-side)*.52
        txt(f,center,y+.72*h,row["label"]+" → "+row["prediction"],11.3,INK,True,"center")
        txt(f,center,y+.48*h,f'{float(row["confidence"]):.2%}',9.7,RED,True,"center")
        txt(f,center,y+.25*h,row["id"].removesuffix(".png"),8.2,MUTED,False,"center")
    save(f,f'{d["version"]}/{d["job"]}/04-errors')


def probabilities(d):
    f=sheet(d,"848 张图的八类预测概率","每列为一张测试图，纵向为八个类别。颜色越深，概率越高。红色短线标记误判列。",
            f'public/{d["job"]}.csv',"横轴为 CSV 数据行序号，从 1 开始，不含表头")
    for part in range(4):
        start=212*part
        a=f.add_axes([.067,.641-.176*part,.89,.132])
        a.imshow(d["prob"][start:start+212].T,vmin=0,vmax=1,interpolation="nearest",cmap=CMAP,aspect="auto")
        a.set_yticks(range(8),SYM,fontsize=8.3)
        ticks=[0,24,49,74,99,124,149,174,199,211]
        a.set_xticks(ticks,[str(start+t+1) for t in ticks],fontsize=8.5)
        errors=np.flatnonzero((d["pred"]!=d["y"])[start:start+212])
        a.scatter(errors,[-.89]*len(errors),marker="|",s=21,lw=1.4,c=RED,clip_on=False)
        a.set_ylim(7.5,-.5)
    bar=f.add_axes([.747,.825,.195,.012])
    bar.imshow(np.linspace(0,1,101)[None,:],aspect="auto",cmap=CMAP)
    bar.set_xticks([0,50,100],["0%","50%","100%"],fontsize=8.2)
    bar.set_yticks([])
    save(f,f'{d["version"]}/{d["job"]}/05-probabilities')


def render_run(d):
    for draw in (curve,epochs,evaluation,mistakes,probabilities):
        draw(d)
    print(d["version"],d["job"],flush=True)

GUIDE = {
    "01-split":"数据划分与人工清洗",
    "02-review":"28 张分歧图与最终裁定",
    "03-design":"七种模型与训练配置",
    "04-public":"两轮准确率与宏 F1",
    "05-ablation":"清洗后消融对照",
    "06-change":"逐组宏 F1 变化",
    "07-labels":"清洗后逐类 F1",
    "08-confusion":"四对符号互判",
    "09-selection":"最佳轮次与训练时长",
    "10-audit":"两轮数据与权重审计",
}
for code in MODELS:
    GUIDE["model-"+code] = code+" 的两轮学习曲线"
for seed in SEEDS:
    GUIDE["seed-"+str(seed)] = f"种子 {seed} 的逐组配对结果"
TYPES = {"01-curves":"训练曲线","02-epochs":"逐轮数值","03-test":"混淆矩阵","04-errors":"全部错例","05-probabilities":"预测概率"}


def summary(data):
    old, new = [read(p/"results/public/results.json") for p in VERSIONS.values()]
    source="results/public/results.json   +   experiments/clean-v1/results/public/results.json"
    def start(key,subtitle,foot,src=source):
        return page(GUIDE[key],subtitle,"G04    /    "+key.split("-")[0].upper(),src,foot)

    def export(key):
        save(f,"overview/"+key,True)

    def val(code, r, field="macro_f1"):
        return [s[field] for s in r[code]["runs"]]

    def diff(x,y):
        return (np.array(x)-np.array(y))*100

    def color(i,j):
        if j==0:
            return INK
        return TEAL if float(rows[i][j])>0 else RED if float(rows[i][j])<0 else MUTED

    m,n=[read(v/"results/data.json") for v in VERSIONS.values()]
    doc=read(ROOT/"data/annotations/H6-94F7C3667A/G04-训练集清洗决定.json")
    changes=[r for r in doc["rows"] if r["action"]!="keep"]
    assert len(changes)==20 and len(doc["rows"])==800
    key="01-split"
    f=start(key,"HASYv2 第 6 折    /    训练 6,867 → 6,854 张    /    验证 764 张，公开测试 848 张","每类抽检 100 张，改标不改变总量","results/data.json   +   experiments/clean-v1/results/data.json   +   H6-94F7C3667A")
    rows=[]
    for i,s in enumerate(SYM):
        gone=sum(r["action"]=="drop" and r["original_class"]==i for r in changes)
        out=sum(r["action"]=="relabel" and r["original_class"]==i for r in changes)
        inc=sum(r["action"]=="relabel" and r["final_class"]==i for r in changes)
        rows.append([s,m["counts"]["train"][i],out,inc,gone,*[n["counts"][k][i] for k in ("train","val","test")]])
    rows.append(["合计",*np.sum(np.array([row[1:] for row in rows]),axis=0)])
    table(f,(.04,.195,.92,.59),["类别","首轮训练","改出","改入","剔除","清洗后训练","验证","测试"],rows,
          [.75,1,.7,.7,.7,1.2,.8,.8],8,12.3)
    txt(f,.043,.136,"800 张初标    /    772 张与原标一致    /    28 张复标后保留 8 张、改标 7 张、剔除 13 张    /    验证与测试数组逐项相同",11.4,MUTED)
    export(key)
    key="02-review"
    f=start(key,"标题给出原标签和最终动作。保留 8 张，改标 7 张，剔除 13 张。图像取自首轮训练输入。","HASYv2   /   Martin Thoma","data/annotations/H6-94F7C3667A   +   data/hasy8/hasy8.npz")
    with np.load(ROOT/"data/hasy8/hasy8.npz") as z:
        bank=dict(zip(z["train_id"],z["train_x"]))
    review=sorted([r for r in doc["rows"] if not r["match"]],key=lambda r:("keep relabel drop".index(r["action"]),r["id"]))
    assert len(review)==28
    for i,r in enumerate(review):
        x=.04+(i%7)*.132
        y=.636-(i//7)*.177
        rect(f,x,y,.125,.157,GREY)
        ax=f.add_axes([x+.005,y+.039,.045,.08])
        ax.imshow(bank[r["id"]],cmap="Greys",vmin=0,vmax=255,interpolation="nearest")
        ax.axis("off")
        act,co={"keep":("保留",BLUE),"relabel":("改为 "+r["final_label"],TEAL),"drop":("剔除",RED)}[r["action"]]
        txt(f,x+.085,y+.11,r["original_label"]+"   "+act,10,co,True,"center")
        txt(f,x+.085,y+.055,r["id"][:-4],9.6,INK,False,"center")
    export(key)
    key="03-design"
    f=start(key,"MiniDL 0.2.0    /    每种配置 3 个种子 × 2 轮实验    /    每次训练 20 轮，共 840 轮记录","输入 1 × 24 × 24   /   输出 8 类","两轮 results/runs/*/config.json   +   src/train.py")
    rows=[[k,MODELS[k],new[k]["params"],new[k]["active"],"有" if k in ("E3","E5","E6") else "无",
           "有" if k in ("E4","E5","E6") else "无","有" if k in ("E6","C1") else "无"] for k in MODELS]
    table(f,(.04,.252,.92,.54),["编号","模型","总参数","有效参数","行投影","列投影","平移增强"],rows,[.6,2.45,1,1,1,1,1],fs=12)
    txt(f,.04,.189,"Adam   /   学习率 0.001   /   交叉熵损失   /   批量 64   /   随机种子 42、137、2026   /   验证宏 F1 选轮",12,TEAL,True)
    txt(f,.04,.13,"首轮 Python 3.15.1、NumPy 2.5.5。清洗后 Python 3.14.6、NumPy 2.4.6。环境差异限制了两轮间的因果解释。",11,MUTED)
    export(key)
    key="04-public"
    f=start(key,"公开测试集 848 张    /    每点为三个种子的均值，误差线为样本标准差    /    蓝色为首轮，绿色为清洗后","重复使用同一批 848 张测试图")
    for i,field in enumerate(["accuracy","macro_f1"]):
        x=.083+.468*i
        txt(f,x,.765,["准确率","宏 F1"][i],14,INK,True)
        txt(f,x+.405,.765,"首轮    /    清洗后",10,MUTED,False,"right")
        a=f.add_axes([x,.18,.28,.54])
        for j,code in enumerate(MODELS):
            for offset,stats,c in [(-.14,old,BLUE),(.14,new,TEAL)]:
                a.errorbar(100*stats[code][field],j+offset,xerr=100*stats[code][field+"_sd"],
                           fmt="o",color=c,ms=6,lw=1.6,capsize=3)
            txt(f,x+.335,.72-(j+.5)*.54/7,f'{old[code][field]:.2%}',10.4,BLUE,False,"right")
            txt(f,x+.409,.72-(j+.5)*.54/7,f'{new[code][field]:.2%}',10.4,TEAL,True,"right")
        a.set_yticks(range(7),list(MODELS))
        a.set_ylim(6.5,-.5)
        a.set_xlim(*[(94.6,98.2),(93.2,97.1)][i])
        a.xaxis.set_major_formatter(PercentFormatter(100,0))
        a.xaxis.set_major_locator(MaxNLocator(5,integer=True))
        a.tick_params(pad=7,labelsize=10)
        a.grid(axis="x",color=LINE)
    txt(f,.04,.108,"清洗后 E6 准确率最高，C1 宏 F1 最高。两者宏 F1 相差约 0.005 个百分点。",11,MUTED)
    export(key)
    key="05-ablation"
    f=start(key,"差值为左侧模型减右侧模型的测试宏 F1，单位为百分点。绿色表示提高，红色表示下降。","C1 为首轮后追加的探索性对照")
    rows=[]
    for x,y,why in [("E2","E1","卷积与全连接"),("E3","E2","行投影"),("E4","E2","列投影"),("E5","E2","双投影"),("C1","E2","基础 CNN 加平移"),("E6","E5","双投影加平移"),("E6","C1","平移条件下加双投影")]:
        delta=diff(val(x,new),val(y,new))
        rows.append([x+" − "+y,why,*[f"{v:+.3f}" for v in [*delta,delta.mean()]]])
    table(f,(.04,.212,.92,.575),["对照","考察因素","种子 42","种子 137","种子 2026","平均差"],rows,
          [1.1,2.4,1,1,1,1],fs=12.2,special=lambda i,j:INK if j<2 else color(i,j))
    txt(f,.04,.142,"两组平移对照的均值均提高，但种子 2026 的增幅较大。E6 与 C1 的差值随种子改变方向。",11.8,MUTED)
    export(key)
    key="06-change"
    f=start(key,"清洗后减首轮，单位为百分点。正值表示提高，负值表示下降。","按同配置、同种子配对")
    rows=[]
    for code in MODELS:
        delta=diff(val(code,new),val(code,old))
        rows.append([code,*[f"{v:+.3f}" for v in [*delta,delta.mean()]]])
    table(f,(.04,.219,.92,.573),["模型","种子 42","种子 137","种子 2026","平均变化"],rows,fs=13,special=color)
    txt(f,.04,.145,"E2 三个种子均下降，E3 在不同种子下变化方向不同。两轮的运行环境也有差异，无法单独归因于清洗。",11.5,MUTED)
    export(key)
    key="07-labels"
    f=start(key,"八类符号各自的测试 F1，按三个种子取平均。深色代表较高的 F1。","每类等权计算宏 F1")
    a=f.add_axes([.097,.219,.842,.514])
    mat=np.array([new[k]["f1"] for k in MODELS])
    a.imshow(mat,aspect="auto",vmin=.8,vmax=1,cmap=CMAP)
    a.set_yticks(range(7),list(MODELS))
    a.set_xticks(range(8),[s+f"  ({count})" for s,count in zip(SYM,n["counts"]["test"])],fontsize=11)
    a.tick_params(pad=8)
    a.xaxis.tick_top()
    for (j,k),v in np.ndenumerate(mat):
        a.text(k,j,f"{v:.2%}",ha="center",va="center",color="white" if v>.94 else INK,weight="bold",fontsize=11.3)
    txt(f,.097,.146,"括号内是测试图数。∄ 只有 31 张，且在七种配置中 F1 均最低。",12,INK)
    export(key)
    key="08-confusion"
    f=start(key,"清洗后每次测试的平均错误张数。每一对都统计双向误判，其余错误归入跨对。","分母为 848 张   /   三个种子取均值")
    rows=[]
    for code in MODELS:
        pairs=new[code]["pair_errors"]
        total=848-np.mean(val(code,new,"correct"))
        rows.append([code,*[f"{v:.2f}" for v in [*pairs,total-sum(pairs),total]]])
    table(f,(.04,.215,.92,.574),["模型","∈ ↔ ∉","⊂ ↔ ⊆","⊃ ↔ ⊇","∃ ↔ ∄","跨对","总错误"],rows,fs=12.6)
    txt(f,.04,.143,"表中小数来自三次运行取平均。各列分别四舍五入，分项之和可能与总数略有差异。",11.5,MUTED)
    export(key)
    key="09-selection"
    f=start(key,"每格按种子 42、137、2026 排列。耗时取日志末轮的累计秒数，不能将累计时间再次求和。","不同运行环境的时间不作加速比","两轮 results/runs/*/history.json   +   config.json")
    rows=[]
    for code in MODELS:
        rows.append([code,*["  /  ".join(str(i) for i in val(code,m,"epoch")) for m in (old,new)],
                     *["  /  ".join(f"{i:.2f}" for i in val(code,m,"seconds")) for m in (old,new)]])
    table(f,(.04,.21,.92,.575),["模型","首轮最佳轮","重训最佳轮","首轮累计耗时（秒）","重训累计耗时（秒）"],rows,[.65,1.2,1.2,2.1,2.1],fs=11.3)
    txt(f,.04,.145,"最佳轮按验证宏 F1 选择，同分取验证损失较低的一轮。训练仍完成全部 20 轮。",11.7,MUTED)
    export(key)
    key="10-audit"
    f=start(key,"重建公开测试混淆矩阵并核对归档权重摘要。数字以保存的训练、预测和审计记录为准。","不含真实笔迹外测","results/audit.json   +   experiments/clean-v1/results/audit.json   +   两轮逐图预测")
    rows=[]
    for v,ds in data.items():
        one=read(VERSIONS[v]/"results/audit.json")
        rows.append([one["unique_inputs"],len(ds),sum(len(d["log"]["epoch"]) for d in ds),
                     sum(len(d["rows"]) for d in ds),sum(848-d["run"]["correct"] for d in ds),len(one["verified_runs"])])
    counts=[[label,*[f"{v:,}" for v in vs]] for label,vs in zip(["不重复输入图像","训练配置 × 种子","轮次记录","公开测试预测记录","误判记录","权重摘要"],zip(*rows))]
    table(f,(.04,.253,.92,.54),["归档核对项","首轮","清洗后"],counts,[1.6,1,1],fs=13)
    txt(f,.04,.185,"两轮合计 35,616 条预测和 1,038 条误判，均来自同一批 848 张测试图。重复出现的图像按每次模型预测分别计数。",11.4,MUTED)
    txt(f,.04,.125,"完整复核命令    python -B src/audit.py     ·     python -B src/verify_clean.py",11.6,TEAL,True)
    export(key)

    for code in MODELS:
        key="model-"+code
        f=start(key,MODELS[code]+"    /    蓝色为首轮，绿色为清洗后。实线为三次均值，阴影为均值 ± 样本标准差。横轴为轮次。","验证集 764 张   /   同一划分","results/runs   +   experiments/clean-v1/results/runs    /    history.json")
        for i,(metric,title) in enumerate([("train_loss","训练损失"),("val_loss","验证损失"),("val_acc","验证准确率"),("val_f1","验证宏 F1")]):
            a=axes(f,[.094+.468*(i%2),.531 if i<2 else .148,.389,.212],title,pct=i>1)
            for version,col in zip(VERSIONS,(BLUE,TEAL)):
                values=np.array([d["log"][metric] for d in data[version] if d["code"]==code])
                mu,sd=values.mean(0),values.std(0,ddof=1)
                a.fill_between(X,mu-sd,mu+sd,color=col,alpha=.12,lw=0)
                trend(a,mu,col)
        export(key)
    for seed in SEEDS:
        key=f"seed-{seed}"
        f=start(key,"按测试图 ID 一一对齐。首轮与重训的正确数均以 848 为分母，差值单位为百分点。","错转对减去对转错等于正确数变化","experiments/clean-v1/results/paired.csv   /   两轮逐图预测表")
        rows=[]
        for d,e in zip(data["first"],data["clean"],strict=True):
            if d["seed"]!=seed:
                continue
            assert d["job"]==e["job"] and [r["id"] for r in d["rows"]]==[r["id"] for r in e["rows"]]
            before=d["pred"]==d["y"]
            after=e["pred"]==e["y"]
            rows.append([d["code"], before.sum(), after.sum(), (~before & after).sum(), (before & ~after).sum(),
                         f'{diff(after.mean(),before.mean()):+.3f}',f'{diff(e["run"]["macro_f1"],d["run"]["macro_f1"]):+.3f}'])
        table(f,(.04,.217,.92,.572),["配置","首轮正确","重训正确","错转对","对转错","准确率差","宏 F1 差"],rows,
              [.75,1,1,1,1,1.18,1.18],fs=12,special=lambda i,j:INK if j<5 else color(i,j))
        txt(f,.04,.144,"准确率相同也可能对应不同错例。可回到两轮同一组的错例图和逐图预测表核对。",11.7,MUTED)
        export(key)

def index(data):
    from xml.etree import ElementTree
    from PIL import Image
    import io
    source_url="https://github.com/Losen-Bear/DeepLearning/tree/7f8588c98df1566ba2101242a714fe24b135a622/"
    readme="""# 训练与评估图集

**42 组实验，840 条逐轮记录，230 张 PNG，另附 20 份 SVG。** 每组都保留 20 轮训练过程及最佳权重的公开评估。图片为 2400 × 1350，适配 16∶9。SVG 中的文字已转为路径，分歧样本图内嵌原始像素。

在 GitHub 点击下表查看原图。下载项目后双击本目录的 [index.html](index.html)，可以离线切换模型、种子、训练阶段和图片类型。原始数据版本为 [7f8588c]("""+source_url+""")。对应的 [逐轮原值](epochs.csv)保留全部 840 行，[运行清单](runs.csv)记录输入、训练代码和权重摘要。所有指标均从已保存的日志或预测重绘，图中有四舍五入。

## 论文和答辩选图

建议按 01 数据划分、02 裁定示例、03 配置、E6 曲线、04 公共测试、05 消融、06 清洗变化、07 类别短板的顺序讲解。说明准确率和宏 F1 的区别，并保留三种随机种子的波动。详细数值、错例和概率图适合放在附录。

| 主题 | 幻灯片用图 | 论文排版 |
| --- | --- | --- |
"""
    for k,title in GUIDE.items():
        readme+=f"| {title} | [PNG](overview/{k}.png) | [SVG](overview/{k}.svg) |\n"
    readme+="""
## 图像证据的范围

- 横轴对应 1–20 轮。训练损失和准确率在每个批次更新前计算，按样本数加权。验证指标在该轮结束后计算。虚线标记验证宏 F1 最高的权重，同分取验证损失较低者。训练仍完成 20 轮。
- 单轮耗时由日志累计秒数作差得到，包含该间隔的验证等开销。不同软件环境、并发及机器负载会影响耗时。
- 每组的混淆矩阵、全部错例和预测概率都来自选中权重。两轮共 35,616 条测试预测，1,038 次误判。不同模型反复使用同一组 848 张图，图中编号可在逐图 CSV 检索。
- 日志没有逐批指标、训练集宏 F1 或逐轮测试结果。图表只呈现已记录数据及注明的派生值，并非原始屏幕截图。80 张真实笔迹未参与这些实验。
- 公开符号图来自 Martin Thoma 的 [HASYv2](https://zenodo.org/records/259444)，衍生数据库沿用 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)。

## 逐组原图

"""
    er,rr=io.StringIO(newline=""),io.StringIO(newline="")
    eout,rout=csv.writer(er),csv.writer(rr)
    cols=["epoch","train_loss","train_acc","val_loss","val_acc","val_f1","seconds"]
    eout.writerow(["version","run",*cols,"selected"])
    rout.writerow(["version","run","best_epoch","val_f1","test_correct","test_accuracy","test_macro_f1","errors","input_sha256","train_sha256","weights_sha256","run_directory","predictions"])
    for v,ds in data.items():
        readme+=f"### {TITLES[v]}\n\n| 配置与种子 | 曲线 | 20 轮记录 | 公开测试 | 错例 | 测试概率 | 最佳轮 |\n| --- | --- | --- | --- | --- | --- | ---: |\n"
        for d in ds:
            job=d["job"]
            base=f"{v}/{job}"
            links=" | ".join(f"[{name}]({base}/{key}.png)" for key,name in TYPES.items())
            readme+=f'| {job} | {links} | {d["run"]["epoch"]} |\n'
            for row in zip(*(d["log"][k] for k in cols),strict=True):
                eout.writerow([v,job,*row,int(row[0]==d["run"]["epoch"])])
            run=d["run"]
            path=d["folder"].relative_to(ROOT).as_posix()
            rout.writerow([v,job,run["epoch"],run["val_f1"],run["correct"],run["accuracy"],run["macro_f1"],848-run["correct"],
                           d["cfg"]["input_sha256"],d["cfg"]["train_sha256"],d["audit"]["weights_sha256"],path,
                           (d["folder"].parents[1]/"public"/(job+".csv")).relative_to(ROOT).as_posix()])
        readme+="\n"
    readme+="""## 复核与重新绘制

从仓库根目录安装依赖和中文字体（微软雅黑或 Noto Sans CJK SC），依次执行以下命令。复核命令不需要重新训练或外测。重绘会更新本图集，不写入训练目录。绘图时不同系统的字体、压缩方式可能影响文件字节。

~~~bash
python -B src/audit.py
python -B src/verify_clean.py
python -B src/atlas.py --check
python -B src/atlas.py
~~~
"""
    web=(ROOT/"tools/atlas-template.html").read_text(encoding="utf8")
    web=web.replace("__GUIDE__",json.dumps(GUIDE,ensure_ascii=False)).replace("__TYPES__",json.dumps(TYPES,ensure_ascii=False))
    files={"README.md":readme.encode(),"index.html":web.encode(),"epochs.csv":er.getvalue().encode("utf-8-sig"),
           "runs.csv":rr.getvalue().encode("utf-8-sig")}
    paths=[OUT/"overview"/(key+ext) for key in GUIDE for ext in (".png",".svg")]
    paths += [OUT/v/d["job"]/(k+".png") for v,ds in data.items() for d in ds for k in TYPES]
    assert len(paths)==len(set(paths))==250
    sums=[]
    for p in paths:
        if p.suffix==".png":
            with Image.open(p) as im:
                assert im.size==(2400,1350)
                im.verify()
        else:
            assert ElementTree.parse(p).getroot().tag.endswith("svg")
        sums.append(sha(p)+"  "+p.relative_to(OUT).as_posix())
    files["SHA256SUMS"]=("\n".join(sums)+"\n").encode()
    return files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="check data, index and image integrity only")
    mode.add_argument("--index-only",action="store_true",help="rebuild indexes for rendered figures")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires Python without -O")
    data={v:list(records(v)) for v in VERSIONS}
    assert len(data["first"])==len(data["clean"])==21
    assert sum(848-d["run"]["correct"] for ds in data.values() for d in ds)==1038
    if not (args.check or args.index_only):
        for ds in data.values():
            for d in ds:
                render_run(d)
        summary(data)
    for name,content in index(data).items():
        if args.check:
            assert (OUT/name).read_bytes()==content,name
        else:
            (OUT/name).write_bytes(content)
    print("Verified 42 runs, 840 epochs, 35616 predictions, 1038 errors, 230 PNG and 20 SVG files.")


if __name__=="__main__":
    main()
