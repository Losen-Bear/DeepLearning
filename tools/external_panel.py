"""G04 holdout viewer. All data processing runs in separate Python processes."""
from pathlib import Path
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk
import traceback
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import external_session as session

PY = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)
NAVY, INK, TEAL, FADE = "#102f41", "#193a4b", "#007565", "#526c79"
BG, LINE, MINT, RED, PALE = "#edf3f5", "#dce7eb", "#d8f3ec", "#af402c", "#ffede6"
FONT = "Microsoft YaHei UI"
SYM = session.SYMBOLS
JOBS = session.JOBS


def box(parent, color="white", **pack):
    f = tk.Frame(parent, bg=color)
    f.pack(**pack)
    return f


def label(parent, text, size=10, color=INK, bold=False, **pack):
    kw = {"textvariable": text} if isinstance(text, tk.Variable) else {"text": text}
    w = tk.Label(parent, **kw, fg=color, bg=parent["bg"], anchor="w",
                 font=(FONT, -size-3, "bold" if bold else "normal"))
    w.pack(**pack)
    return w


def button(parent, text, fn, primary=False, **pack):
    w = tk.Button(parent, text=text, command=fn, font=(FONT, -14, "bold"), cursor="hand2",
                  relief="flat", bd=0, padx=13, pady=7, bg=TEAL if primary else "#e5eef1",
                  fg="white" if primary else NAVY, activebackground=MINT, disabledforeground="#78959b")
    w.pack(**pack)
    return w


def note(c, x, y, text, size=14, color=INK, bold=False, anchor="w"):
    c.create_text(x, y, text=text, anchor=anchor, fill=color,
                  font=(FONT, -size, "bold" if bold else "normal"))


def rect(c, x, y, w, h, color):
    c.create_rectangle(x, y, x+w, y+h, fill=color, outline="")


def open_local(path):
    if os.name == "nt":
        os.startfile(str(path))
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def photo(ink, side, parent):
    im = Image.fromarray(255-ink).resize((side, side), Image.Resampling.NEAREST)
    return ImageTk.PhotoImage(im, master=parent)


class Panel:
    def __init__(self, window, work=None):
        if work is None:
            work = session.WORK if session.WORK.exists() or not session.ARCHIVE.exists() else session.ARCHIVE
        self.archived = work == session.ARCHIVE
        self.win, self.work = window, work
        self.output = work / "outputs"
        self.report = self.output / "external"
        window.title("一笔之差  ·  G04 真实笔迹外测")
        window.configure(bg=BG)
        window.geometry(f"{min(1230,window.winfo_screenwidth()-24)}x{min(845,window.winfo_screenheight()-76)}")
        window.minsize(960, 640)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.events = queue.Queue()
        self.busy, self.ready, self.done = "", False, False
        self.mode, self.page, self.index = 0, 0, 0
        self.results, self.pics, self.live = {}, [], []
        self.confirm = tk.BooleanVar(window)
        self.msg = tk.StringVar(window, "点击「核验与预览」，先检查权重和笔迹。此步骤不计算外测成绩。")
        self.stage = tk.StringVar(window, "等待核验")
        top = box(window, NAVY, fill="x")
        label(top, "G04   /   真实笔迹外测", 18, "white", True, side="left", padx=20, pady=14)
        label(top, self.stage, 12, "#91e9d6", True, side="right", padx=20)
        label(top, "clean-v1     ·     7 种配置  ×  3 个种子", 11, "#cfe1e7", side="right")
        actions = box(window, fill="x")
        self.prepare = button(actions, "1   核验与预览", lambda: self.launch("preview"),
                              True, side="left", padx=(16, 10), pady=11)
        self.check = tk.Checkbutton(actions, text="已核对笔迹、权重与指标", variable=self.confirm,
                                    command=self.controls, font=(FONT, -14), bg="white", fg=INK,
                                    activebackground="white", cursor="hand2")
        self.check.pack(side="left")
        self.go = button(actions, "2   开始正式外测", self.start, True, side="left", padx=12)
        self.folder = button(actions, "结果目录", lambda: open_local(self.output),
                             side="right", padx=(6,16))
        self.export = button(actions, "查看归档图表" if self.archived else "导出图表与数据",
                             lambda:open_local(self.output/"figures") if self.archived else self.launch("export"), side="right")
        self.progress = ttk.Progressbar(window, maximum=21)
        self.progress.pack(fill="x")
        foot = box(window, NAVY, side="bottom", fill="x")
        label(foot, self.msg, 10, "white", side="left", padx=15, pady=9)
        self.logs = []
        button(foot, "运行记录", self.show_log, side="right", padx=8, pady=5)
        nav = box(window, BG, fill="x", padx=15, pady=10)
        self.nav = [button(nav, s, lambda i=i:self.switch(i), side="left", padx=(0,5)) for i,s in
                    enumerate(["实验方案", "笔迹与预测", "泛化对比", "混淆矩阵"])]
        self.filters = box(nav, BG, side="right")
        self.who = self.choice(["全员", *"ABCDE"], 6)
        self.only = self.choice(["全部样本", "仅错例"], 9)
        self.job = self.choice(["待预测"], 11)
        self.prev = button(self.filters, "‹", lambda:self.turn(-1), side="left", padx=(4,0))
        self.pages = label(self.filters, "1 / 2", side="left", padx=5)
        self.next = button(self.filters, "›", lambda:self.turn(1), side="left")
        self.canvas = tk.Canvas(window, bg="white", highlightthickness=0, width=850, height=390)
        self.canvas.pack(expand=True, fill="both", padx=15, pady=(0,13))
        self.canvas.bind("<Configure>", lambda e:self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<MouseWheel>", lambda e:self.turn(-1 if e.delta>0 else 1))
        self.tiles = []
        if work.exists():
            try:
                self.restore()
            except Exception as exc:
                self.error(exc)
        self.controls()

    def choice(self, values, width):
        w = ttk.Combobox(self.filters, values=values, width=width, state="readonly", font=(FONT,-14))
        w.current(0)
        w.bind("<<ComboboxSelected>>", lambda e:self.filter_changed())
        w.pack(side="left", padx=3)
        return w

    def restore(self):
        preview = session.verify_snapshot(self.work)
        self.expected = session.digest(self.work/"preview.json")
        source = session.model_dir(self.work)
        self.public = session.read(source/"results/public/results.json")
        self.audit = session.read(source/"results/audit.json")["verified_runs"]
        with np.load(self.output/"verified.npz", allow_pickle=False) as z:
            self.images, self.ids, self.y = z["images"], z["ids"].tolist(), z["labels"]
        self.logs.append(f"核验批次  {preview['created']}\n{self.work}")
        if (self.work/"complete.json").exists():
            session.check_complete(self.work)
            self.results = session.read(self.report/"results.json")
            self.live = JOBS.copy()
            self.job["values"] = self.live
            self.job.set("E6_42")
            self.done = True
            self.stage.set("已完成   /   1,680 次预测")
            self.msg.set("已读取外测记录。切换模型查看逐图概率，点击「导出图表与数据」可单独生成报告。")
            if self.archived:
                self.stage.set("只读归档   /   1,680 次预测")
                self.msg.set("已读取小组正式结果。点击「结果目录」查看 ZIP、图表和逐图数据，无需再次外测。")
            self.progress["value"] = 21
        elif (self.work/"locked.json").exists() or self.report.exists():
            raise ValueError("发现未完成的外测，请查看运行记录和外测目录。现有记录不会被覆盖。")
        else:
            self.stage.set("权重  21 / 21     笔迹  80 / 80")
            self.msg.set("每人 16 张，每类 10 张。请翻页核对笔迹，点击「实验方案」查看每组最佳轮次和核验记录。")
        self.ready = True
        self.switch(2 if self.done else 1)

    def controls(self):
        idle = not self.busy
        can = idle and not self.archived and self.ready and not self.done and not (self.work/"locked.json").exists()
        for w, ok in [(self.prepare,idle and not self.work.exists()),(self.go,can and self.confirm.get()),
                      (self.check,can),(self.export,idle and self.done),(self.folder,self.output.exists())]:
            w.configure(state="normal" if ok else "disabled")
        for i, w in enumerate(self.nav):
            enabled = i == 0 or (i == 1 and self.ready) or self.done
            w.configure(state="normal" if enabled else "disabled",
                        bg=NAVY if self.mode==i else BG, fg="white" if self.mode==i else INK)
        for w in self.filters.winfo_children():
            w.pack_forget()
        if self.mode == 1:
            for w in (self.who, self.only, self.job, self.prev, self.pages, self.next):
                w.pack(side="left", padx=3)
            for w in (self.only,self.job):
                w.configure(state="readonly" if self.live else "disabled")
        elif self.mode == 3:
            self.job.pack(side="left", padx=3)
        self.draw()

    def switch(self, mode):
        self.mode = mode
        self.controls()

    def filter_changed(self):
        self.page = 0
        self.draw()

    def turn(self, direction):
        if self.mode == 1:
            self.page = max(0, self.page + direction)
            self.draw()

    def click(self, event):
        for x,y,w,h,index in self.tiles:
            if x<=event.x<x+w and y<=event.y<y+h:
                self.index = index
                self.draw()
                return

    def draw(self):
        c = self.canvas
        w,h = c.winfo_width(), c.winfo_height()
        if w<880 or h<330:
            return
        c.delete("all")
        self.pics, self.tiles = [], []
        [self.plan,self.gallery,self.compare,self.matrix][self.mode](c,w,h)

    def plan(self,c,w,h):
        note(c,24,32,"真实书写能保留多少识别能力？",22,NAVY,True)
        note(c,w-22,31,"独立留出集    /    只用于最终评估",14,TEAL,True,"e")
        items = [("公开测试","848 张","HASYv2 第 6 折"),("真实笔迹","80 张","5 人 × 16 张 · 每类 10 张"),
                 ("主指标","宏 F1","辅助指标为准确率"),("对照组","E6  /  C1","同一批笔迹，按种子配对")]
        for i,(tag,val,hint) in enumerate(items):
            x = 20+i*(w-32)/4
            rect(c,x,59,(w-32)/4-9,86,MINT if i==2 else BG)
            note(c,x+14,76,tag,13,FADE)
            note(c,x+14,101,val,20,TEAL if i==2 else NAVY,True)
            note(c,x+14,128,hint,12,FADE)
        note(c,24,169,"权重清单   /   按验证集宏 F1 选轮",16,NAVY,True)
        note(c,w-22,169,"核验通过后显示最佳轮次及权重 SHA-256 前 8 位" if not self.ready else
             "核验通过    ·    完整摘要见结果目录上一级的 preview.json",12,FADE,False,"e")
        left = .32*w
        dy = (h-222)/8
        for i,title in enumerate(["模型与特征", "种子 42", "种子 137", "种子 2026"]):
            x = 24 if not i else left + (i-1)*(w-left)/3
            note(c,x,186+dy/2,title,13,FADE,True)
        names = ["基础 MLP","基础 CNN","CNN + 行投影","CNN + 列投影","CNN + 双投影","双投影 + 平移增强","CNN + 平移增强"]
        for i,code in enumerate(session.CODES):
            y = 186+(i+1)*dy
            rect(c,20,y,w-40,dy-1,BG if i%2==0 else "white")
            note(c,31,y+dy/2,code,14,TEAL,True)
            note(c,75,y+dy/2,names[i],13)
            for j,seed in enumerate(session.SEEDS):
                key = f"{code}_{seed}"
                text = "待核验"
                if self.ready:
                    entry = self.audit[key]
                    text = f"第 {entry['best_epoch']:02} 轮    ·    {entry['weights_sha256'][:8]}"
                note(c,left+j*(w-left)/3,y+dy/2,text,13,INK if self.ready else FADE)
        note(c,24,h-17,"先核验，再看图，最后确认外测。不会重新训练，也不会根据外测成绩调整权重。",13,FADE)

    def gallery(self,c,w,h):
        data = session.rows(self.report/(self.job.get()+".csv")) if self.live else None
        selected = [i for i,key in enumerate(self.ids)
                    if (self.who.get()=="全员" or key[0]==self.who.get()) and
                    (not data or self.only.current()==0 or data[i]["prediction"]!=data[i]["label"])]
        count = max(1,(len(selected)+39)//40)
        self.page = min(count-1,self.page)
        self.pages.configure(text=f"{self.page+1} / {count}")
        self.prev.configure(state="normal" if self.page else "disabled")
        self.next.configure(state="normal" if self.page+1<count else "disabled")
        show = selected[40*self.page:40*self.page+40]
        x0 = w-286
        rect(c,x0,0,w-x0,h,"#f5f9fa")
        note(c,18,24,f"笔迹样本    /    {len(selected)} 张",16,NAVY,True)
        note(c,x0-15,24,"橙色为错例    ·    点击查看置信度" if data else "24 × 24 模型输入    ·    反色放大",13,FADE,False,"e")
        if not show:
            note(c,x0/2,h/2,"当前筛选下没有错例",17,TEAL,True,"center")
            return
        if self.index not in show:
            self.index=show[0]
        dx,dy = (x0-23)/8,(h-56)/5
        side = int(min(dx-14,dy-27))
        for pos,i in enumerate(show):
            x,y = 12+(pos%8)*dx,45+(pos//8)*dy
            wrong = data and data[i]["label"]!=data[i]["prediction"]
            rect(c,x,y,dx-4,dy-4,TEAL if i==self.index else PALE if wrong else BG)
            self.tiles.append((x,y,dx,dy,i))
            pic=photo(self.images[i],side,c)
            self.pics.append(pic)
            c.create_image(x+dx/2-2,y+side/2+3,image=pic)
            note(c,x+dx/2-2,y+dy-15,self.ids[i]+"  "+SYM[self.y[i]],13,
                 "white" if i==self.index else RED if wrong else INK,True,"center")
        i = self.index
        x = x0+19
        note(c,x,27,self.ids[i]+"    /    书写者 "+self.ids[i][0],17,NAVY,True)
        side = min(142,int(h*.265))
        self.pics.append(photo(self.images[i],side,c))
        c.create_image(x+side/2,50+side/2,image=self.pics[-1])
        note(c,x+side+18,62,"真实标签",13,FADE)
        note(c,x+side+22,93,SYM[self.y[i]],32,NAVY,True)
        if not data:
            note(c,x,side+84,"同伴盲审与提示一致",15,TEAL,True)
            note(c,x,side+117,"没有运行模型预测。",14,FADE)
            note(c,x,side+143,"请检查字形、方向及标签。",14,FADE)
            return
        r=data[i]
        col=TEAL if r["label"]==r["prediction"] else RED
        note(c,x,side+79,f"预测  {r['prediction']}     {float(r['confidence']):.2%}",18,col,True)
        note(c,x,side+108,"八类预测概率",13,FADE)
        for j,s in enumerate(SYM):
            y = side+127+(j+.5)*(h-side-143)/8
            v=float(r[s])
            note(c,x,y,s,16,INK,True)
            rect(c,x+27,y-4,141,8,LINE)
            rect(c,x+27,y-4,v*141,8,col if s==r["prediction"] else "#7ea8af")
            note(c,w-18,y,f"{v:.2%}",13,INK,False,"e")


    def compare(self,c,w,h):
        note(c,20,28,"从公开测试到真实书写",21,NAVY,True)
        note(c,w-20,27,"三种子均值   ·   差值 = 外测 − 公开（百分点）",14,FADE,False,"e")
        xs=[.055,.18,.322,.45,.585,.723,.854]
        heads=["配置","公开宏 F1","外测宏 F1","宏 F1 差值","公开准确率","外测准确率","准确率差值"]
        dy=(h-178)/8
        rect(c,18,54,w-36,dy,NAVY)
        for x,title in zip(xs,heads):
            note(c,w*x,54+dy/2,title,14,"white",True,"center")
        for i,k in enumerate(session.CODES):
            p,e=self.public[k],self.results[k]
            y=54+(1+i)*dy
            rect(c,18,y,w-36,dy-1,MINT if k in ("E6","C1") else BG if i%2==0 else "white")
            row=[k]
            for m in ("macro_f1","accuracy"):
                row += [f"{p[m]:.2%}", f"{e[m]:.2%}", f"{(e[m]-p[m])*100:+.3f}"]
            for j,(x,v) in enumerate(zip(xs,row)):
                col = RED if v.startswith("-") else TEAL if v.startswith("+") else INK
                note(c,x*w,y+dy/2,v,15,col,j in (0,2,5),"center")
        note(c,22,h-94,"E6 − C1     /     平移增强相同，加入双投影后外测宏 F1 的变化",15,NAVY,True)
        for i,(a,b) in enumerate(zip(self.results["E6"]["runs"], self.results["C1"]["runs"])):
            note(c,24+i*.30*w,h-58,f"种子 {a['seed']}      {(a['macro_f1']-b['macro_f1'])*100:+.3f}  个百分点",15,TEAL,True)
        note(c,22,h-21,"只有 5 名书写者。各模型使用相同的 80 张图，1,680 次预测不代表 1,680 个独立样本。",13,FADE)

    def matrix(self,c,w,h):
        code,seed = self.job.get().split("_")
        r = next(a for a in self.results[code]["runs"] if a["seed"]==int(seed))
        note(c,23,30,f"{self.job.get()}    /    {r['correct']} 张正确，共 80 张",18,NAVY,True)
        note(c,w-23,30,f"宏 F1   {r['macro_f1']:.2%}        准确率   {r['accuracy']:.2%}",16,TEAL,True,"e")
        size = min((w*.54-72)/8,(h-122)/8)
        note(c,22,69,"行是真实类别，列是预测类别，格内为张数",14,FADE)
        for i,s in enumerate(SYM):
            note(c,56+(i+.5)*size,97,s,17,INK,True,"center")
            note(c,33,112+(i+.5)*size,s,17,INK,True,"center")
            for j,n in enumerate(r["cm"][i]):
                x,y=56+j*size,112+i*size
                color=TEAL if i==j and n>=7 else MINT if i==j else PALE if n else BG
                rect(c,x,y,size-2,size-2,color)
                note(c,x+size/2-1,y+size/2-1,str(n),14,
                     "white" if color==TEAL else RED if i!=j and n else INK if n else "#96a7b2",True,"center")
        x=w*.56
        note(c,x,72,"按书写者统计",15,NAVY,True)
        people=session.rows(self.report/"by-writer.csv")
        for j,row in enumerate(r for r in people if r["编号"]==code and r["种子"]==seed):
            y=100+j*(h*.40-35)/5
            note(c,x,y,row["书写人"],15,TEAL,True)
            rect(c,x+32,y-5,w*.44-196,10,BG)
            rect(c,x+32,y-5,(w*.44-196)*float(row["正确率"]),10,TEAL)
            note(c,w-22,y,f"{row['正确数']} / 16    {float(row['正确率']):.2%}",14,INK,True,"e")
        y0=h*.41+80
        note(c,x,y0,"逐类 F1",15,NAVY,True)
        for i,s in enumerate(SYM):
            u,v=x+(i//4)*w*.21,y0+31+(i%4)*(h-y0-44)/4
            note(c,u,v,s,17,INK,True)
            note(c,u+44,v,f"{r['f1'][i]:.2%}",15,TEAL,True)

    def show_log(self):
        w=tk.Toplevel(self.win)
        w.title("外测运行记录")
        view=tk.Text(w,bg=NAVY,fg="white",wrap="word",width=94,height=24,font=(FONT,-14),padx=12,pady=12)
        view.pack(fill="both",expand=True)
        view.insert("end","\n".join(self.logs) or "等待核验")
        view.see("end")
        view.configure(state="disabled")

    def start(self):
        if self.archived or self.busy or self.done or not self.ready or not self.confirm.get():
            return
        if messagebox.askokcancel("确认正式外测",
            "确认小组已锁定 clean-v1 的 21 份权重和 80 张笔迹？\n\n"
            "主指标为宏 F1，辅助指标为准确率，按书写者统计。全部 21 组使用相同笔迹，不据此调整模型。\n\n"
            "确认后立即运行。完成后可重复查看、导出，不会重复预测。",
            parent=self.win, default="cancel"):
            self.launch("run")

    def launch(self, action):
        if self.busy or self.archived:
            return
        self.busy=action
        args=[str(PY),"-B","-u",str(ROOT/"src/external_session.py"),action]
        if action=="run":
            args+=["--confirmed",self.expected]
            self.mode=1
            self.stage.set("正式外测   /   0 组")
            self.msg.set("正在核对已确认的输入…")
        elif action=="preview":
            self.stage.set("核验中   /   不计算外测成绩")
            self.msg.set("正在核验归档，请稍候…")
        else:
            self.stage.set("正在导出")
            self.msg.set("从已保存的预测生成报表，不会再次运行模型。")
        self.progress["value"]=0
        self.controls()
        def worker():
            try:
                env=dict(os.environ,PYTHONIOENCODING="utf-8",PYTHONUTF8="1")
                env.pop("PYTHONOPTIMIZE",None)
                with subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8", errors="replace",
                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
                    for line in proc.stdout:
                        self.events.put(line.rstrip())
                self.events.put(proc.returncode)
            except Exception:
                self.events.put(traceback.format_exc())
                self.events.put(-1)
        threading.Thread(target=worker,daemon=False).start()
        self.win.after(60,self.pump)

    def update_line(self,line):
        self.logs.append(line)
        if line.endswith(" OK") and line.split()[0] in session.CODES:
            self.progress["value"] = 3*(1+session.CODES.index(line.split()[0]))
            self.msg.set(line.split()[0]+" 的三份权重及公开预测复算通过。")
        if not line.startswith("G04 "):
            return
        event=json.loads(line[4:])
        if event["kind"]=="step":
            self.msg.set(event["text"])
            if "count" in event:
                self.progress["value"]=event["count"]
        if event["kind"]=="prediction":
            job=event["job"]
            self.live.append(job)
            self.job["values"]=self.live
            self.job.set(job)
            self.progress["value"]=len(self.live)
            self.stage.set(f"已预测   {len(self.live)*80} / 1,680")
            self.msg.set(f"{job}    宏 F1   {event['f1']:.2%}     准确率   {event['accuracy']:.2%}    ·    正在逐组评估")
            self.controls()

    def pump(self):
        try:
            while True:
                item=self.events.get_nowait()
                if isinstance(item,int):
                    action,self.busy=self.busy,""
                    if item:
                        raise RuntimeError(self.logs[-1][-350:] if self.logs else "子进程未完成")
                    if action=="export":
                        self.stage.set("导出完成")
                        self.progress["value"]=21
                        self.msg.set("图表在 figures，原始结果在 external。完整压缩包为 G04-external-v1.zip。")
                        self.controls()
                        open_local(self.output)
                    else:
                        self.restore()
                        if action=="run":
                            self.launch("export")
                    return
                self.update_line(item)
                if item.startswith('G04 {"kind": "prediction"'):
                    break
        except queue.Empty:
            pass
        except Exception as e:
            self.error(e)
            if not self.busy:
                self.controls()
                return
        self.win.after(70,self.pump)

    def error(self,e):
        self.logs.append(traceback.format_exc())
        self.stage.set("请检查运行记录")
        self.msg.set("图表未导出，可单独重试。预测已保留。" if self.done else "操作未完成，请检查运行记录。不会覆盖已有数据。")
        messagebox.showerror("真实笔迹外测",str(e)[:500],parent=self.win)

    def close(self):
        if self.busy:
            messagebox.showinfo("任务运行中","请等待当前任务结束后关闭，避免中断写入。",parent=self.win)
        else:
            self.win.destroy()


if __name__=="__main__":
    root=tk.Tk()
    try:
        panel=Panel(root, session.WORK if "--local" in sys.argv else None)
        root.mainloop()
    except Exception:
        messagebox.showerror("启动失败",traceback.format_exc(),parent=root)
        raise
