"""G04 desktop monitor. Only the separate holdout viewer reads handwriting."""
from pathlib import Path
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk
import traceback
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'workspaces' / 'clean-v1'
OUT = WORK / 'results'
OLD = ROOT / 'results'
PY = Path(sys.executable).with_name('python.exe') if os.name == 'nt' else Path(sys.executable)
MODELS = {'E2':'基础 CNN','E1':'全连接 MLP','E3':'CNN + 行投影','E4':'CNN + 列投影',
          'E5':'CNN + 双投影','E6':'双投影 + 平移增强','C1':'CNN + 平移增强'}
JOBS = [f'{k}_{s}' for s in (42,137,2026) for k in MODELS]
NAVY,TEAL,ORANGE,BLUE = '#163647','#006f62','#b5521c','#3266bd'
FG,MUTED,BG,LINE = '#163647','#526978','#eef3f5','#dfe8eb'
FONT='Microsoft YaHei UI'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def preflight():
    import numpy as np
    raw = ROOT/'data/hasy8/hasy8.npz'
    block = WORK/'data/hasy8/hasy8.npz'
    meta = read(OUT/'data.json')
    c = meta['cleaning']
    decisions = ROOT/'data/annotations/H6-94F7C3667A/G04-训练集清洗决定.json'
    check(PY.exists(), '未找到 Python 解释器')
    check(c['batch']=='H6-94F7C3667A' and sha(decisions)==c['decisions_sha256'], '清洗批次或裁定文件不符')
    check(sha(raw)==c['source_sha256'] and sha(block)==c['output_sha256'], '数据文件与记录的摘要不符')
    check(meta['totals']=={'train':6854,'val':764,'test':848}, '数据量与本次实验不符')
    with np.load(raw,allow_pickle=False) as a, np.load(block,allow_pickle=False) as b:
        for split,n in [('val',764),('test',848)]:
            for suffix in ('x','y','id'):
                key=split+'_'+suffix
                check(len(b[key])==n and np.array_equal(b[key],a[key]),key+' 与首轮不一致')
        rows = read(decisions)['rows']
        drop = {r['id'] for r in rows if r['action']=='drop'}
        relabel = {r['id']:r['final_class'] for r in rows if r['action']=='relabel'}
        check(len(drop)==13 and len(relabel)==7 and len(a['train_id'])==6867, '裁定数量不符')
        keep = np.array([key not in drop for key in a['train_id']])
        y = [relabel.get(i,v) for i,v in zip(a['train_id'],a['train_y']) if i not in drop]
        check(len(y)==6854 and np.array_equal(y,b['train_y']), '改标或剔除结果不符')
        for k in ('train_x','train_id'):
            check(np.array_equal(a[k][keep],b[k]), k+' 与原图未对齐')
    return c['output_sha256'],sha(ROOT/'src/train.py')


def best(log):
    return max(log,key=lambda r:(r['val_f1'],-r['val_loss']))


def status(job, fingerprint):
    folder=OUT/'runs'/job
    if not folder.exists():
        return '待训练'
    try:
        cfg=read(folder/'config.json')
        if not cfg.get('verified'):
            return '未完成'
        log=read(folder/'history.json')
        if (f"{cfg['code']}_{cfg['seed']}"==job and
            (cfg['input_sha256'],cfg['train_sha256'])==fingerprint and
            (cfg['train_size'],cfg['val_size'],cfg['epochs'],cfg['batch'],cfg['lr'],cfg['optimizer'])==
            (6854,764,20,64,.001,'MiniDL Adam') and
            [r['epoch'] for r in log]==list(range(1,21)) and
            best(log)['epoch']==cfg['best_epoch'] and
            abs(best(log)['val_f1']-cfg['best_val_f1'])<1e-10 and (folder/'best.npz').is_file()):
            return '已验证'
        return '版本不符'
    except (OSError,ValueError,KeyError,TypeError,IndexError):
        return '需检查'


def run_cli(script, args, notify):
    env=dict(os.environ,INKMATH_WORKDIR=str(WORK),PYTHONIOENCODING='utf-8',PYTHONUTF8='1')
    env.pop('PYTHONOPTIMIZE',None)
    proc=subprocess.Popen([str(PY),'-B','-u',str(ROOT/'src'/script),*args],
              cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
              encoding='utf-8',errors='replace',stdin=subprocess.DEVNULL,
              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    with proc.stdout:
        for line in proc.stdout:
            notify(line.rstrip())
    if proc.wait():
        raise RuntimeError(f'{script} 执行中断，请查看下方日志。')


def execute(pending, evaluate, stop, send):
    fingerprint=preflight()
    if evaluate:
        check(all(status(j,fingerprint)=='已验证' for j in JOBS),'公开评估需要 21 组通过验证')
        for script in ('evaluate.py','audit.py'):
            send('log','运行 '+script)
            run_cli(script,[],lambda line:send('log',line))
        return '公开评估与审计通过，可打开结果目录查看 public 文件夹。'
    n=0
    for job in pending:
        if stop.is_set():
            break
        state=status(job,fingerprint)
        if state=='已验证':
            continue
        check(state=='待训练',f'{job} 存在未完成或版本不符的文件，请按指导书排错。')
        send('start',job)
        code,seed=job.split('_')
        run_cli('train.py',['--codes',code,'--seeds',seed,'--workers','1'],
                lambda line:send('log',line))
        check(status(job,fingerprint)=='已验证',job+' 未通过回读检查')
        send('verified',job)
        n+=1
    return ('已按要求暂停。' if stop.is_set() else '训练任务结束。')+f'本次新完成 {n} 组。'


class Plot(tk.Canvas):
    def __init__(self,parent,title,keys,percent):
        super().__init__(parent,bg='white',height=225,width=330,highlightthickness=0)
        self.keys,self.percent,self.title=keys,percent,title
        self.rows=[]
        self.bind('<Configure>',lambda e:self.draw())
        self.bind('<Motion>',self.hover)
        self.bind('<Leave>',lambda e:self.delete('hover'))

    def draw(self,rows=None):
        if rows is not None:
            self.rows=rows
        self.delete('all')
        w,h=self.winfo_width(),self.winfo_height()
        if w<200 or h<120:return
        def label(x,y,s,color=MUTED,anchor='w',size=9,weight='normal'):
            self.create_text(x,y,text=s,fill=color,anchor=anchor,font=(FONT,size,weight))
        label(16,19,self.title,FG,size=11,weight='bold')
        for i,(k,text,col) in enumerate(self.keys):
            label(17+i*102,46,'● '+text,col)
        x0,x1,y0,y1=55,w-24,72,h-31
        if y1<=y0:return
        X=lambda e:x0+(e-1)*(x1-x0)/19
        self.left,self.right=x0,x1
        vals=[r[k] for r in self.rows for k,*_ in self.keys]
        low=max(0,(int(min(vals)*10)-1)/10) if vals and self.percent else 0
        high=1 if self.percent or not vals else max(.1,max(vals)*1.08)
        Y=lambda v:y1-(v-low)*(y1-y0)/(high-low)
        for j in range(5):
            v=low+j*(high-low)/4
            self.create_line(x0,Y(v),x1,Y(v),fill=LINE)
            label(x0-7,Y(v),f'{v:.0%}' if self.percent else f'{v:.2f}',anchor='e')
        for e in [1,5,10,15,20]:
            label(X(e),y1+15,str(e),anchor='center')
        if not self.rows:
            label((x0+x1)/2,(y0+y1)/2,'等待第 1 轮日志',anchor='center')
            return
        mark=best(self.rows)['epoch']
        self.create_line(X(mark),y0,X(mark),y1,dash=(3,3),fill='#8b9ca5')
        for k,_,col in self.keys:
            pts=[(X(r['epoch']),Y(r[k])) for r in self.rows]
            if len(pts)>1:self.create_line(*pts,width=2,fill=col)
            for x,y in pts:self.create_oval(x-2,y-2,x+2,y+2,fill=col,outline=col)

    def hover(self,e):
        self.delete('hover')
        if not self.rows or not hasattr(self,'left'):return
        i=round((e.x-self.left)*19/(self.right-self.left))
        if not 0<=i<len(self.rows):return
        r=self.rows[i]
        t='第 '+str(i+1)+' 轮\n'+'\n'.join(s+'   '+(f'{r[k]:.2%}' if self.percent else f'{r[k]:.4f}') for k,s,_ in self.keys)
        x=e.x+12 if e.x<self.winfo_width()/2 else e.x-182
        self.create_rectangle(x,64,x+169,72+20*(1+len(self.keys)),fill=NAVY,outline='',tags='hover')
        self.create_text(x+9,69,text=t,anchor='nw',font=(FONT,9),fill='white',tags='hover')

class App:
    def __init__(self,root):
        self.root=root
        root.title('一笔之差  ·  G04 模型训练')
        root.configure(bg=BG)
        root.geometry(f'{min(1220,root.winfo_screenwidth()-30)}x{min(835,root.winfo_screenheight()-85)}')
        root.minsize(940,650)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.report_callback_exception=self.report
        self.events=queue.Queue()
        self.stop=threading.Event()
        self.busy=False
        self.replay=None
        self.job=JOBS[0]
        self.logrows=[]
        self.states={}
        self.fingerprint=None
        self.info=tk.StringVar(value='正在检查数据…')
        self.phase=tk.StringVar(value='清洗后训练')
        self.count=tk.StringVar()
        self.chosen=tk.StringVar(value=self.job)
        self.stats=[tk.StringVar(value='—') for _ in range(5)]
        def frame(parent,bg='white',**kw):
            f=tk.Frame(parent,bg=bg)
            f.pack(**kw)
            return f
        def text(parent,s,sz=10,fg=FG,bold=False,**kw):
            args={'text':s} if isinstance(s,str) else {'textvariable':s}
            l=tk.Label(parent,**args,font=(FONT,sz,'bold' if bold else 'normal'),
                       bg=parent['bg'],fg=fg,anchor='w')
            l.pack(**kw)
            return l
        def button(parent,s,fn,primary=False):
            b=tk.Button(parent,text=s,command=fn,relief='flat',bd=0,cursor='hand2',
                        font=(FONT,10,'bold'),bg=TEAL if primary else '#e6eff0',
                        fg='white' if primary else NAVY,disabledforeground='#799797',
                        padx=12,pady=7,activebackground='#b8e1db')
            b.pack(side='left',padx=(0,8))
            return b
        header=frame(root,NAVY,fill='x')
        text(header,'G04    /    清洗后模型重训',15,'white',True,side='left',padx=18,pady=13)
        self.external=button(header,'真实笔迹外测',self.open_external,True)
        self.viewer=None
        text(header,self.count,11,'#90ebd6',True,side='right',padx=19)
        text(header,'训练 6,854    ·    验证 764    ·    公开测试 848',10,'#d4e4e9',side='right')
        controls=frame(root,fill='x',padx=14,pady=(12,0))
        inner=frame(controls,fill='x',padx=12,pady=10)
        self.sel=ttk.Combobox(inner,values=JOBS,textvariable=self.chosen,width=10,state='readonly',font=(FONT,11))
        self.sel.pack(side='left',padx=(0,10))
        self.sel.bind('<<ComboboxSelected>>',lambda e:self.select())
        self.go=button(inner,'开始单组训练',lambda:self.begin('one'),True)
        self.batch=button(inner,'补齐 21 组',lambda:self.begin('many'))
        self.pause=button(inner,'本组结束后暂停',self.request_stop)
        self.demo=button(inner,'回放首轮',self.toggle_demo)
        self.evaluate=button(inner,'公开评估与审计',lambda:self.begin('eval'))
        button(inner,'打开结果',self.open_folder)
        strip=frame(root,BG,fill='x',padx=16,pady=7)
        text(strip,self.phase,11,TEAL,True,side='left')
        text(strip,'CPU   /   Adam   ·   学习率 0.001   ·   批量 64   ·   20 轮',9,MUTED,side='right')
        tiles=frame(root,fill='x',padx=14)
        for i,k in enumerate(['当前轮次','训练损失','验证准确率','验证宏 F1','最佳验证宏 F1  /  轮次']):
            t=frame(tiles,side='left',expand=True,fill='both',padx=10,pady=7)
            text(t,k,9,MUTED,fill='x')
            text(t,self.stats[i],14,TEAL if i==4 else NAVY,True,fill='x')
        self.progress=ttk.Progressbar(root,maximum=20)
        self.progress.pack(fill='x',padx=14,pady=(3,8))
        charts=frame(root,BG,fill='both',expand=True,padx=14)
        self.loss=Plot(charts,'交叉熵损失',[('train_loss','训练损失',BLUE),('val_loss','验证损失',ORANGE)],False)
        self.score=Plot(charts,'准确率与宏 F1',[('train_acc','训练准确率',BLUE),('val_acc','验证准确率',ORANGE),('val_f1','验证宏 F1',TEAL)],True)
        self.loss.pack(side='left',fill='both',expand=True,padx=(0,5))
        self.score.pack(side='left',fill='both',expand=True,padx=(5,0))
        text(root,'横轴为训练轮次，虚线标记当前最佳轮。移动鼠标查看数值。每轮结束更新一次，回放仅展示首轮历史。',9,MUTED,fill='x',padx=16,pady=5)
        foot=frame(root,fill='x',padx=14,pady=(0,12))
        text(foot,self.info,10,TEAL,True,fill='x',padx=10,pady=4)
        self.logs=tk.Text(foot,bg=NAVY,fg='#e1f4f6',height=5,wrap='word',font=('Consolas',10),bd=0,padx=10,pady=6,state='disabled')
        self.logs.pack(fill='x')
        self.write('输出目录  '+str(OUT))
        self.write('首次建议选 E2_42。可先回放，再退出回放并启动训练。请勿同时从其他窗口运行同一任务。')
        self.refresh()
        self.select()
        self.root.after(180,self.pump)

    def report(self,kind,error,tb):
        self.write(''.join(traceback.format_exception(kind,error,tb)))
        messagebox.showerror('面板错误',str(error),parent=self.root)

    def write(self,line):
        self.logs.configure(state='normal')
        self.logs.insert('end',line+'\n')
        self.logs.see('end')
        self.logs.configure(state='disabled')

    def refresh(self):
        try:
            self.fingerprint=preflight()
            self.states={j:status(j,self.fingerprint) for j in JOBS}
        except Exception as e:
            self.states={}
            self.write('数据检查失败  '+str(e))
            self.info.set('请先核对 clean-v1 的数据和路径。')
        self.controls()

    def controls(self):
        n=sum(v=='已验证' for v in self.states.values())
        self.count.set(f'已验证   {n} / 21')
        idle=not self.busy and self.replay is None
        def enable(b,yes):
            b.configure(state='normal' if yes else 'disabled')
        enable(self.go,idle and self.states.get(self.job)=='待训练')
        enable(self.batch,idle and '待训练' in self.states.values() and all(s in ('待训练','已验证') for s in self.states.values()))
        enable(self.evaluate,idle and n==21)
        enable(self.external,idle)
        enable(self.pause,self.busy=='many' and not self.stop.is_set())
        enable(self.demo,not self.busy)
        self.demo.configure(text='退出回放' if self.replay is not None else '回放首轮')
        self.sel.configure(state='readonly' if idle else 'disabled')

    def display(self,rows):
        self.logrows=rows
        values=['0 / 20','—','—','—','—']
        if rows:
            r=rows[-1]
            b=best(rows)
            values=[f"{r['epoch']} / 20",f"{r['train_loss']:.4f}",f"{r['val_acc']:.2%}",
                    f"{r['val_f1']:.2%}",f"{b['val_f1']:.2%}  /  第 {b['epoch']} 轮"]
        for s,v in zip(self.stats,values):s.set(v)
        self.progress['value']=len(rows)
        self.loss.draw(rows)
        self.score.draw(rows)

    def read_log(self):
        try:
            rows=read(OUT/'runs'/self.job/'history.json')
            if rows!=self.logrows:self.display(rows)
        except (OSError,ValueError):
            pass  # The CLI rewrites the JSON file once per epoch.

    def title(self,prefix):
        self.phase.set(f"{prefix}   /   {self.job}   ·   {MODELS[self.job.split('_')[0]]}")

    def select(self):
        self.job=self.chosen.get()
        self.display([])
        self.read_log()
        self.title('清洗后  ·  '+self.states.get(self.job,'未就绪'))
        if self.states:
            bad=[k for k,v in self.states.items() if v not in ('待训练','已验证')]
            self.info.set(('需检查 '+', '.join(bad)+'。按指导书排查，面板不会覆盖已有文件。') if bad else
                          '数据核验通过。选择单组训练或查看首轮历史，公开评估将在 21 组完成后启用。')
        self.controls()

    def toggle_demo(self):
        if self.replay is not None:
            self.replay=None
            self.select()
            return
        self.replay=read(OLD/'runs'/self.job/'history.json')
        self.display([])
        self.title('历史回放  ·  清洗前 6,867 张')
        self.info.set('正在加速回放历史记录。未运行训练，不会写入第二轮目录。')
        self.controls()
        self.advance(self.replay)

    def advance(self,rows):
        if self.replay is not rows:return
        n=len(self.logrows)+1
        self.display(rows[:n])
        if n<len(rows):self.root.after(430,lambda:self.advance(rows))
        else:self.info.set('首轮回放结束。点击“退出回放”返回清洗后的工作区。')

    def request_stop(self):
        self.stop.set()
        self.info.set('等待本组完成并校验，再暂停余下训练。')
        self.controls()

    def open_folder(self):
        os.startfile(str(OUT if OUT.exists() else ROOT))

    def open_external(self):
        if self.busy or self.replay is not None:
            return
        from external_panel import Panel
        child=tk.Toplevel(self.root)
        child.transient(self.root)
        try:
            self.viewer=Panel(child)
            child.grab_set()
            self.root.wait_window(child)
        finally:
            self.viewer=None
            if child.winfo_exists():
                child.destroy()

    def begin(self,mode):
        if self.busy or self.replay is not None:return
        self.refresh()
        if not self.states:return
        jobs=[self.job] if mode=='one' else [j for j in JOBS if self.states[j]=='待训练']
        if mode=='eval':
            if any(v!='已验证' for v in self.states.values()):return
            msg='对 848 张公开测试图评估并审计全部权重，重写 clean-v1 下的 public 报告。不会使用真实笔迹。'
        else:
            if not jobs or any(self.states[j]!='待训练' for j in jobs):
                self.select()
                return
            msg=('启动 '+self.job if mode=='one' else f'串行训练剩余 {len(jobs)} 组')+'，每组 20 轮。请确保没有其他训练程序正在运行。'
        if not messagebox.askokcancel('确认执行',msg+'\n\n'+str(OUT),parent=self.root):return
        self.stop.clear()
        self.busy=mode
        self.controls()
        self.info.set('正在执行公开评估与审计…' if mode=='eval' else '正在核对本次训练的输入文件…')
        def worker():
            def send(kind,value):self.events.put((kind,value))
            try:
                send('finish',execute(jobs,mode=='eval',self.stop,send))
            except Exception as exc:
                send('log',traceback.format_exc())
                send('error',str(exc))
        threading.Thread(target=worker,daemon=False).start()

    def pump(self):
        try:
            while True:
                k,v=self.events.get_nowait()
                if k=='start':
                    self.job=v
                    self.chosen.set(v)
                    self.title('训练中')
                    self.display([])
                    self.info.set(v+' 正在训练。第一轮完成后显示曲线。')
                    self.write('开始 '+v+'   |   模型  种子  轮次  验证宏F1  累计秒数')
                elif k=='log':self.write(v)
                elif k=='verified':
                    self.read_log()
                    self.states[v]='已验证'
                    self.controls()
                    self.write(v+'  权重回读通过')
                elif k in ('finish','error'):
                    self.busy=False
                    self.refresh()
                    self.select()
                    self.info.set(v.splitlines()[0][:74])
                    self.write(v)
                    if k=='error':messagebox.showerror('本次操作未完成',v,parent=self.root)
        except queue.Empty:
            pass
        finally:
            self.root.after(280,self.pump)
        if self.busy in ('one','many'):
            self.read_log()
            if self.logrows and not self.stop.is_set():
                self.info.set(f"{self.job}   ·   已记录 {len(self.logrows)} 轮   ·   训练累计 {self.logrows[-1]['seconds']:.1f} 秒")

    def close(self):
        if self.viewer is not None:
            self.viewer.win.lift()
            return
        if self.busy:
            if self.busy=='many' and not self.stop.is_set():
                if messagebox.askyesno('训练仍在运行','要在本组完成后暂停吗？请等当前组通过验证后再关闭。',parent=self.root):
                    self.request_stop()
            else:
                messagebox.showinfo('任务进行中','请等本次任务结束后再关闭，避免写入不完整。',parent=self.root)
        else:self.root.destroy()


if __name__=='__main__':
    window=tk.Tk()
    try:
        app=App(window)
        window.mainloop()
    except Exception:
        messagebox.showerror('启动失败',traceback.format_exc(),parent=window)
        raise
