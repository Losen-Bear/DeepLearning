"""Report generation only. The input predictions are never recalculated."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import numpy as np

import atlas as art
from external_session import CODES, SEEDS, SYMBOLS, JOBS, read, rows, require, report_hashes, save, hashes


def write_csv(path, headers, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(headers)
        out.writerows(data)


def data_tables(dest, public, stats):
    comparisons, ablations, classes = [], [], []
    metrics = ["macro_f1","accuracy"]
    for code in CODES:
        for seed,p,e in zip([*SEEDS,"均值"], [*public[code]["runs"],public[code]],
                            [*stats[code]["runs"],stats[code]], strict=True):
            comparisons.append([code,seed,*[x for m in metrics for x in
                                (p[m],e[m],100*(e[m]-p[m]))]])
            for i,s in enumerate(SYMBOLS):
                classes.append([code,seed,s,p["f1"][i],e["f1"][i],100*(e["f1"][i]-p["f1"][i])])
    for a,b in [("E5","E2"),("C1","E2"),("E6","C1")]:
        for seed,x,y in zip([*SEEDS,"均值"], [*stats[a]["runs"],stats[a]],
                            [*stats[b]["runs"],stats[b]], strict=True):
            ablations.append([a,b,seed,*[100*(x[m]-y[m]) for m in metrics]])
    write_csv(dest/"泛化对比.csv",["配置","种子","公开宏F1","外测宏F1","宏F1差值(百分点)",
              "公开准确率","外测准确率","准确率差值(百分点)"],comparisons)
    write_csv(dest/"外测配对.csv",["配置A","配置B","种子","宏F1 A-B(百分点)","准确率 A-B(百分点)"],ablations)
    write_csv(dest/"逐类F1.csv",["配置","种子","类别","公开F1","外测F1","差值(百分点)"],classes)


def overview(dest, public, stats):
    f=art.page("从公开符号到真实笔迹","清洗后 7 种配置   /   3 个随机种子的均值   /   每种配置使用同一批 80 张笔迹",
               "G04    /    泛化对比","clean-v1   ·   public/results.json   +   external/results.json",
               "差值 = 外测 − 公开，单位为百分点")
    for i,(m,title) in enumerate([("macro_f1","宏 F1"),("accuracy","准确率")]):
        left=.07+.48*i
        art.txt(f,left,.761,title,14,art.INK,True)
        art.txt(f,left+.095,.761,"● 公开 848 张",10,art.BLUE)
        art.txt(f,left+.207,.761,"● 外测 80 张",10,art.TEAL)
        art.txt(f,left+.392,.761,"差值",10,art.MUTED,True,"right")
        ax=f.add_axes((left,.165,.321,.55))
        ax.set(xlim=(0,1.03),ylim=(6.5,-.5))
        ax.set_xticks(np.arange(0,1.01,.25),["0","25%","50%","75%","100%"])
        ax.set_yticks(range(7),CODES)
        ax.grid(axis="x",color=art.LINE)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for j,code in enumerate(CODES):
            a,b=public[code][m],stats[code][m]
            for pos,v,color in [(j-.17,a,art.BLUE),(j+.17,b,art.TEAL)]:
                ax.barh(pos,v,.29,color=color)
                ax.text(v-.012 if v>.23 else v+.012,pos,f"{v:.2%}",
                        ha="right" if v>.23 else "left",va="center",fontsize=9.4,
                        color="white" if v>.23 else art.INK)
            ax.text(1.26,j,f"{(b-a)*100:+.3f}",va="center",ha="right",
                    fontsize=10.4,color=art.RED if b<a else art.TEAL)
    art.save(f,dest/"01-generalization",vector=True)
    f=art.page("三个种子下的外测表现","主指标为宏 F1   /   均值与样本标准差基于 3 次训练   /   5 名书写者，每人 16 张",
               "G04    /    外测结果","external/results.json    ·    1,680 次预测对应 80 张独立留出图",
               "E6 和 C1 使用相同的平移增强")
    values=[]
    for k in CODES:
        r=stats[k]
        values.append([k,*[f"{x['macro_f1']:.2%}" for x in r["runs"]],
                       *[f"{r[m]:.2%} ± {r[m+'_sd']:.2%}" for m in ("macro_f1","accuracy")]])
    art.table(f,(.04,.27,.92,.505),["配置","种子 42","种子 137","种子 2026","宏 F1","准确率"],values,
              [.7,1,1,1,1.55,1.55])
    for j,(a,b) in enumerate([("E5","E2"),("C1","E2"),("E6","C1")]):
        x=.19+.31*j
        art.txt(f,x,.207,a+" − "+b+"   /   外测宏 F1",10.5,art.MUTED,True,"center")
        art.txt(f,x,.142,f"{100*(stats[a]['macro_f1']-stats[b]['macro_f1']):+.3f} 个百分点",14,art.TEAL,True,"center")
    art.save(f,dest/"02-paired",vector=True)


def run_figures(dest, job, r, records, people, images):
    matrix=np.array(r["cm"])
    f=art.page("真实笔迹混淆矩阵",f"行是真实类别，列是预测类别   /   答对 {r['correct']} 张，共 80 张   /   宏 F1 {r['macro_f1']:.2%}   /   准确率 {r['accuracy']:.2%}",
               "G04    /    "+job, "external/"+job+".csv    ·    external/by-writer.csv","格内为张数，每个类别 10 张")
    a=f.add_axes((.073,.135,.36,.59))
    a.imshow(matrix,vmin=0,vmax=10,cmap=art.CMAP,aspect="auto")
    a.set_xticks(range(8),SYMBOLS,fontsize=14)
    a.set_yticks(range(8),SYMBOLS,fontsize=14)
    a.xaxis.tick_top()
    a.tick_params(length=0)
    for (i,j),n in np.ndenumerate(matrix):
        a.text(j,i,str(n),va="center",ha="center",fontsize=12,weight="bold" if n else "normal",
               color="white" if n>=7 else art.RED if n and i!=j else art.INK if n else "#91a6af")
    values=[[s,*[f"{r[k][i]:.2%}" for k in ("precision","recall","f1")]] for i,s in enumerate(SYMBOLS)]
    art.table(f,(.48,.312,.48,.469),["类别","精确率","召回率","F1"],values)
    art.txt(f,.48,.259,"每位书写者的正确数",11,art.INK,True)
    for i,p in enumerate(people):
        x=.525+.096*i
        art.txt(f,x,.203,p["书写人"],10,art.MUTED,True,"center")
        art.txt(f,x,.149,p["正确数"]+" / 16",13,art.TEAL,True,"center")
    art.save(f,dest/job/"matrix")
    errors=[(i,v) for i,v in enumerate(records) if v["label"]!=v["prediction"]]
    for start in range(0,max(1,len(errors)),24):
        f=art.page(f"真实笔迹错例   /   共 {len(errors)} 张",
                   "真实标签 → 预测类别   /   百分数为预测概率   /   样本编号对应逐图记录",
                   "G04    /    "+job,"external/"+job+".csv    ·    24 × 24 输入图反色放大",
                   f"第 {1+start//24} 页，共 {max(1,(len(errors)+23)//24)} 页")
        if not errors:
            art.txt(f,.5,.45,"本组 80 张全部预测正确",20,art.TEAL,True,"center")
        for t,(i,v) in enumerate(errors[start:start+24]):
            x=.04+(t%6)*.154
            y=.797-(t//6+1)*.17
            art.rect(f,x,y,.149,.161,art.GREY)
            ax=f.add_axes((x+.005,y+.032,.054,.096))
            ax.imshow(images[i],vmin=0,vmax=255,interpolation="nearest",cmap="Greys")
            ax.axis("off")
            art.txt(f,x+.103,y+.117,v["label"]+" → "+v["prediction"],12,art.INK,True,"center")
            art.txt(f,x+.103,y+.078,f"{float(v['confidence']):.2%}",10,art.RED,True,"center")
            art.txt(f,x+.103,y+.039,v["id"],9,art.MUTED,False,"center")
        art.save(f,dest/job/f"errors-{1+start//24:02}")


def export(work, emit):
    out=work/"outputs"
    report=out/"external"
    target=out/"figures"
    archive=out/"G04-external-v1.zip"
    files=report_hashes(work)
    if target.exists():
        saved=read(target/"index.json")
        require(saved["source"]==files and hashes(target,saved["files"])==saved["files"],
                "已有图表与记录不一致，请先将旧 figures 目录另存。")
    else:
        with TemporaryDirectory(dir=out,prefix="render-") as temp:
            dest=Path(temp)/"figures"
            dest.mkdir()
            public=read(work/"results/public/results.json")
            stats=read(report/"results.json")
            people=rows(report/"by-writer.csv")
            with np.load(out/"verified.npz",allow_pickle=False) as z:
                images=z["images"]
            data_tables(dest,public,stats)
            overview(dest,public,stats)
            for i,job in enumerate(JOBS,1):
                code,seed=job.split("_")
                run=next(v for v in stats[code]["runs"] if v["seed"]==int(seed))
                writers=[p for p in people if p["编号"]==code and p["种子"]==seed]
                run_figures(dest,job,run,rows(report/(job+".csv")),writers,images)
                emit("step",text=f"生成混淆矩阵和错例图    {job}    ·    {i} / 21",count=i)
            paths=[p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()]
            save(dest/"index.json",dict(source=files,files=hashes(dest,paths)))
            dest.rename(target)
    if not archive.exists():
        with TemporaryDirectory(dir=out,prefix="pack-") as temp:
            path=Path(temp)/archive.name
            with zipfile.ZipFile(path,"x",zipfile.ZIP_DEFLATED) as z:
                for name in [*read(target/"index.json")["files"],"index.json"]:
                    z.write(target/name,"figures/"+name)
                for name in files:
                    z.write(report/name,"external/"+name)
                for name in ["locked.json","complete.json","results/public/results.json","results/audit.json"]:
                    z.write(work/name,name)
            path.rename(archive)
