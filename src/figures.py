"""Render figures from saved public-fold predictions, 3 training logs per model.
The glyph examples are from Martin Thoma, HASYv2, https://zenodo.org/records/259444.
"""
import csv
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
from prepare import OUT, DATA, SYMS

TO = OUT/"figures"
TO.mkdir(parents=True, exist_ok=True)
TEAL, BLUE, INK, RED = "#00756A", "#435CB0", "#173333", "#BC492E"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
 "font.size":10,"axes.labelcolor":INK,"text.color":INK,"axes.edgecolor":"#CEDBD8","xtick.color":INK,"ytick.color":INK,
 "axes.unicode_minus":False, "axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42})
sym = FontProperties(family=["Segoe UI Symbol","DejaVu Sans"],size=14)
def export(fig,name):
    fig.savefig(TO/(name+".png"),dpi=230,bbox_inches="tight",pad_inches=.055,facecolor="white")
    plt.close(fig)
def read(p):return json.loads(p.read_text(encoding="utf8"))
data=read(OUT/"public/results.json")
def linecharts(key):
    logs=[read(OUT/"runs"/f"{key}_{s['seed']}"/"history.json") for s in data[key]["runs"]]
    fig, axs=plt.subplots(1,2,figsize=(9.7,3.05))
    for ax,metric,title in zip(axs,["loss","acc"],["交叉熵损失","分类正确率"]):
        ax.set_title(title,loc="left",weight="bold",fontsize=12,pad=8)
        for field,c,name in [("train",TEAL,"训练集"),("val",BLUE,"验证集")]:
            a=np.array([[line[field+"_"+metric] for line in l] for l in logs])
            mean=a.mean(0); sd=a.std(0,ddof=1); x=np.arange(1,len(mean)+1)
            ax.fill_between(x,mean-sd,mean+sd,alpha=.11,color=c,lw=0)
            ax.plot(x,mean,c=c,label=name,lw=1.9)
        ax.set_xlim(1,len(x));ax.set_xticks([1,5,10,15,20]);ax.set_xlabel("轮次")
        if metric=="acc":ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        else:ax.set_ylim(bottom=0)
        ax.grid(axis="y",color="#E3EBEA");ax.set_axisbelow(True)
        ax.legend(frameon=False,ncol=2,loc="lower right" if metric=="acc" else "upper right",fontsize=9)
    fig.subplots_adjust(wspace=.26)
    export(fig,key+"-训练曲线")

def matrix(key):
    run=data[key]["runs"][0]
    cm=np.array(run["cm"]); ratio=cm/cm.sum(1,keepdims=True)
    fig,ax=plt.subplots(figsize=(5.45,5.35))
    colors=LinearSegmentedColormap.from_list("g04",["#F1F7F6","#8DD0C2","#006E61"])
    ax.imshow(ratio,vmin=0,vmax=1,cmap=colors)
    ax.set_xticks(np.arange(8),SYMS,fontproperties=sym);ax.set_yticks(np.arange(8),SYMS,fontproperties=sym)
    ax.set_xticks(np.arange(.5,7.6),minor=True);ax.set_yticks(np.arange(.5,7.6),minor=True)
    ax.grid(which="minor",color="white",linewidth=2.5);ax.tick_params(which="both",length=0)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.xaxis.tick_top();ax.set_xlabel("预测类别",labelpad=7);ax.xaxis.set_label_position("top")
    ax.set_ylabel("真实类别",labelpad=7)
    for (i,j),v in np.ndenumerate(cm):
        if v:ax.text(j,i,str(v),ha="center",va="center",color="white" if i==j else RED,weight="bold",fontsize=12)
    export(fig,key+"-42-混淆矩阵")

def errors(key):
    with np.load(DATA/"hasy8.npz",allow_pickle=False) as f:
        bank=dict(zip(f["test_id"],f["test_x"]))
    with (OUT/"public"/f"{key}_42.csv").open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["label"]!=r["prediction"]]
    def panel(cases,n,name):
        m=(len(cases)+n-1)//n
        fig,axs=plt.subplots(m,n,figsize=(1.37*n,1.69*m),squeeze=False)
        for ax in axs.flat:ax.axis("off")
        for ax,r in zip(axs.flat,cases):
            ax.imshow(bank[r["id"]],vmin=0,vmax=255,interpolation="nearest",cmap=LinearSegmentedColormap.from_list("ink",["#F4F7F6",INK]))
            ax.set_title(f'{r["label"]}  →  {r["prediction"]}',fontproperties=sym,color=RED,pad=4)
            ax.text(.5,-.12,r["id"].replace(".png",""),ha="center",va="top",transform=ax.transAxes,fontsize=9)
        fig.subplots_adjust(wspace=.26,hspace=.75)
        export(fig,key+"-42-"+name)
    panel(rows,5,"全部误例")
    if key=="E6":
        chosen=["126394","62889","63798","129588","130572","130573"]
        indexed={r["id"]:r for r in rows}
        selected=[indexed[f"v2-{i}.png"] for i in chosen if f"v2-{i}.png" in indexed]
        if len(selected)==len(chosen):
            panel(selected,6,"误例选读")

def projections():
    with np.load(DATA/"hasy8.npz",allow_pickle=False) as f:
        x,y,ids=(f["train_"+part] for part in ("x","y","id"))
    fig,axes=plt.subplots(1,4,figsize=(10,2.55))
    for ax,j in zip(axes,[2,3,6,7]):
        choices=np.flatnonzero(y==j)
        i=choices[len(choices)//2];img=x[i]/255.
        ax.imshow(img,interpolation="nearest",cmap=LinearSegmentedColormap.from_list("ink",["#f0f7f6",INK]))
        ax.barh(np.arange(24),9*img.mean(axis=1),left=24.8,color=TEAL,height=.78)
        ax.bar(np.arange(24),-9*img.mean(axis=0),bottom=-1.8,color=BLUE,width=.78)
        ax.axis("off");ax.set_ylim(24,-11);ax.set_xlim(-1,34)
        ax.text(.47,-.02,ids[i].split('.')[0],transform=ax.transAxes,ha="center",va="top",fontsize=10)
        ax.set_title(SYMS[j],fontproperties=sym,pad=0)
    fig.subplots_adjust(wspace=.11)
    export(fig,"行列投影示意")
def changes():
    with (OUT/"paired.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(9.1,3.8))
    codes=list(data)
    for j,code in enumerate(codes):
        group=[row for row in rows if row["配置"]==code]
        values=[float(row["宏F1差值(百分点)"]) for row in group]
        ax.plot([min(values),max(values)],[j,j],lw=2,color="#BFD0D1",zorder=1)
        for row,value,color,mark in zip(group,values,[BLUE,TEAL,RED],["o","s","^"],strict=True):
            ax.scatter(value,j,s=46,color=color,marker=mark,label=row["种子"] if j==0 else None,zorder=3)
        ax.text(.53,j,f"{np.mean(values):+.3f}",ha="right",va="center",weight="bold")
    ax.set_yticks(range(len(codes)),codes)
    ax.set_ylim(len(codes)-.5,-.7)
    ax.axvline(0,color=INK,lw=.9,ls="--")
    ax.set_xlim(-1.75,.57)
    ax.set_xticks([-1.6,-1.2,-.8,-.4,0,.4])
    ax.grid(axis="x",color="#E3EBEA",zorder=0)
    ax.set_title("公开测试集宏 F1 变化    /    清洗后减首轮，单位为百分点",loc="left",weight="bold",pad=20)
    ax.legend(frameon=False,ncol=3,loc="lower right",bbox_to_anchor=(1,1.025),fontsize=9,columnspacing=.85,handletextpad=.3)
    ax.text(.53,-.6,"均值",ha="right",va="center",fontsize=9)
    export(fig,"配对变化")


if __name__=="__main__":
    for key in data:linecharts(key)
    for key in data:
        matrix(key);errors(key)
    projections()
    if (OUT/"paired.csv").exists():changes()

