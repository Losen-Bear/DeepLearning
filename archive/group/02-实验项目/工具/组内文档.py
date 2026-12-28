"""从现有实验结果和采集站截图生成组内阅读稿。Windows + Chrome + playwright + PyMuPDF。"""
from pathlib import Path
import json,base64
from playwright.sync_api import sync_playwright
import pymupdf as pdf
root=Path(__file__).resolve().parents[1]
work=root/'内部检查'
out=root.parent/'01-组员资料'
figs=root/'成果/图表'
ed=root/'文档源文件'
ed.mkdir(exist_ok=True)
url='https://inkmath-g04-cxfiow.wigglycurio2048.chatgpt.site'
results=json.loads((root/'成果/public/results.json').read_text('utf8'))
counts=json.loads((root/'成果/data.json').read_text('utf8'))
def img(p,cls,alt):
    s=base64.b64encode(p.read_bytes()).decode('ascii')
    return f'<img class="{cls}" src="data:image/png;base64,{s}" alt="{alt}">'
def plot(name,cls="full"):
    return img(figs/(name+".png"),cls,name)
css="""
*{box-sizing:border-box} @page{size:A4;margin:0}
:root{--ink:#152f32;--text:#264144;--green:#006d60;--line:#d6e3e0;--light:#eaf6f2;--red:#a23e2f;--blue:#435cb0}
body{margin:0;font-family:"Microsoft YaHei","Segoe UI Symbol",sans-serif;font-size:16px;line-height:1.68;color:var(--text);background:#e7edeb;font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact;print-color-adjust:exact}
section{position:relative;background:white;margin:18px auto;width:210mm;height:296.5mm;padding:44px 55px 62px;break-after:page}
section:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center;letter-spacing:.45px}
header{height:38px;padding-bottom:13px;border-bottom:1px solid var(--line);font-size:14px;color:var(--green);font-weight:bold;margin-bottom:24px}
header span:first-child{display:flex;align-items:center;gap:9px}
header i{font-style:normal;font-family:'Segoe UI Symbol';font-size:21px;display:inline-block;text-align:center;width:27px;line-height:27px;border-radius:8px;color:white;background:var(--green)}
footer{position:absolute;bottom:29px;left:55px;right:55px;font-size:13px;color:#607775;border-top:1px solid var(--line);padding-top:9px}
h1,h2,h3,p,ol,ul,figure{margin:0}
h1{font-size:33px;letter-spacing:-.8px;line-height:1.36;color:var(--ink);margin-bottom:9px}
h2{font-size:20px;color:var(--ink);line-height:1.45;margin:22px 0 8px;break-after:avoid}
h3{font-size:17px;color:var(--green);line-height:1.5;margin-bottom:5px}
p+p{margin-top:8px} strong,b{color:var(--ink)}a{color:var(--green);text-underline-offset:3px;text-decoration-thickness:1px}
.lead{color:#42605e;font-size:17px;line-height:1.7;margin-bottom:18px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:22px}
.side{display:grid;grid-template-columns:minmax(0,1fr) 186px;align-items:start;gap:24px}
.side h2:first-child,.pair h2:first-child{margin-top:0}
.side>.mobile{width:100%;border-radius:14px;border:1px solid var(--line)}
.row{display:flex;gap:18px;align-items:center}
.box{padding:16px 19px;background:var(--light);margin:16px 0;color:#234c48;border-radius:11px}
.entry{display:flex;gap:18px;align-items:center;padding:10px 20px 10px 10px;border:1px solid var(--line);border-radius:14px;margin:0 0 20px}
.qr{width:132px;height:132px}
.url{display:block;font:15px/1.6 Consolas,monospace;overflow-wrap:anywhere;margin-top:5px}
.n{display:flex;gap:13px;align-items:flex-start;margin-top:15px}
.n:first-child{margin-top:0}
.n>span{font:bold 15px/27px 'Segoe UI';flex:0 0 27px;text-align:center;background:var(--light);color:var(--green);border-radius:8px;margin-top:1px}
.n h3{margin-bottom:3px}
.tip{border-left:4px solid #d47742;padding:3px 0 3px 14px;margin-top:18px;font-size:15px;line-height:1.7}
.tip b{color:#963f2f}.muted,.caption{font-size:14px;line-height:1.6;color:#506a69}
.caption{margin:7px 0}.small{font-size:15px}.space{margin-top:18px}
table{border-collapse:collapse;width:100%;font-size:15px;line-height:1.6;text-align:left}
td,th{border-bottom:1px solid var(--line);padding:8px 10px;vertical-align:top}
th{background:#eaf4f1;color:#164e49;font-weight:700;text-align:inherit}
td:first-child{font-weight:bold;color:var(--ink)}
.roles td,.roles th{padding:6px 8px}.roles th:first-child,.roles td:nth-child(2){white-space:nowrap}.roles th:nth-child(4){width:31%}.tight td,.tight th{padding:5px 9px}
.center td,.center th{text-align:center;vertical-align:middle}
.mono,code{font: 15px/1.55 Consolas,monospace;color:#134e4c;white-space:nowrap}
.sym{font-family:"Segoe UI Symbol";font-size:1.25em;line-height:1;letter-spacing:1px;color:#006d60}
.arrow{font-family:"Segoe UI Symbol";color:#006d60}
.cover{padding:16px 20px;background:#123f3e;color:white;border-radius:10px}
.cover b{color:#b8f5da}.tiny{font-size:13px}
.badge{font:bold 14px/1.4 Arial;color:var(--green);margin-right:8px}
.full{display:block;width:100%;height:auto}
.matrix{width:350px}.rightnotes{flex:1;font-size:15px}
.rightnotes h3{margin:16px 0 4px}.rightnotes h3:first-child{margin-top:0}
.call{color:var(--green);font-weight:bold}.ref{font-size:14px;line-height:1.62}.ref p+p{margin-top:7px}
.flow{display:flex;align-items:center;justify-content:space-between;gap:6px;border:1px solid var(--line);border-radius:12px;padding:14px 9px;text-align:center;font-size:14px;line-height:1.6}
.flow>div{flex:1}.flow b{color:var(--green);font-size:15px;white-space:nowrap}
.result td,.result th{padding:5px 7px;font-size:14.5px;text-align:right}
.result th:nth-child(-n+2),.result td:nth-child(-n+2){text-align:left}
.result tr:last-child td,.result tr:nth-last-child(2) td{background:#f4f9f7}
.faq p{margin:0 0 10px}.faq b{color:var(--green)}
@media print{body{background:white}section{margin:0}}
@media screen and (max-width:800px){
body{font-size:16px}section{width:100%;height:auto;min-height:0;padding:22px 17px;margin:0 auto 12px}
header{font-size:12px;letter-spacing:0}footer{position:static;margin-top:28px;font-size:12px}
.side,.pair{display:flex;flex-direction:column;gap:16px}.mobile,.side>.mobile{max-width:220px;align-self:center}.row,.entry{flex-direction:column}.entry{text-align:center;padding:14px}
h1{font-size:26px}h2{font-size:19px}.matrix{max-width:100%}.scroll{overflow-x:auto}table{min-width:570px}.flow{flex-wrap:wrap}.url{font-size:13px}.flow>div{min-width:103px}code{white-space:normal}
}
"""
def table(head,rows,css=""):
    return f'<div class="scroll"><table class="{css}"><thead><tr>'+''.join(f'<th>{c}</th>' for c in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{c}</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def steps(rows):
    return ''.join(f'<div class="n"><span>{i}</span><div><h3>{a}</h3><p>{b}</p></div></div>' for i,(a,b) in enumerate(rows,1))
def compose(name,pages):
    ll=[]
    for n,(title,lead,content) in enumerate(pages,1):
        h=f'<header><span><i>∉</i>一笔之差　/　第 4 组</span><span>{name[3:]}</span></header>'
        f=f'<footer><span>深度学习　·　组内阅读稿　·　2026.12.26</span><span>{n:02} / {len(pages):02}</span></footer>'
        ll.append(f'<section>{h}<main><h1>{title}</h1><p class="lead">{lead}</p>{content}</main>{f}</section>')
    s=f'<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{name[3:]} ｜ 第 4 组</title><style>{css}</style><body>'+"".join(ll)+"</body></html>"
    (ed/(name+'.html')).write_text(s,encoding='utf8')
    return (name,len(pages))
docs=[]

ring=list("ABCDE")
handoff=table(["我的编号","写完发给","我要复核","我交给组长的文件"],[
    [w,ring[(i+1)%5],ring[i-1]+" 的文件",f'<code>G04-{ring[i-1]}-by-{w}.json</code>'] for i,w in enumerate(ring)],"center tight")
collect=steps([
("先选自己的编号","组内先分好 A–E，每人占用一个编号。进入「书写采集」，点右上角选择编号。全程只写符号，不写姓名、学号或签名。"),
("照提示自然书写两轮","每格只写一个。用手指或触控笔在白框内写，尽量居中、离边缘留一点空白。第二轮换了顺序，仍按屏幕提示写，保持自己的习惯。"),
("检查后保存","写错可「撤销」一笔或「重写」本格。点「保存并继续」进入下一格。点击下方进度中的符号可返回修改。"),
("导出完整采集文件","第 16 格点「保存并导出」，选择「下载 JSON 文件」或「系统分享文件」。例如 A 应把 <code>G04-A-raw.json</code> 私发给 B。")])
review=steps([
("保持自己的编号","收到上一位的 raw 文件，切至「同伴复核」，点「导入采集文件」再选文件。比如 B 收到了 A 的笔迹，仍然选择 B。"),
("只按眼前的笔迹判断","系统随机展示 16 张图，隐藏原题。点与图形最接近的符号。看不清、缺笔导致含义不明或两种都像，就选「无法辨认」。不要查看 JSON 里的原题。"),
("按真实判断导出","复核完成后会显示一致、标签不同和无法辨认的数量。保留分歧，点「导出复核结果」，把带 by 的 JSON 私发给组长。它已包含原笔迹和复核标签。")])
docs.append(compose("01-手机采集与同伴复核",[
("写 16 个符号，再帮一位组员复核","先分好 A–E 五个编号。每人书写 8 类符号各两次，再独立判断另一位组员的 16 张图。",f"""
<div class="entry">{img(out/'采集入口.png','qr','手机采集入口')}<div><h3>扫码或点链接，用系统浏览器打开</h3><p class="small">无需登录。请避开无痕模式，保存进度后继续用同一浏览器。</p><a class="url" href="{url}">{url}</a></div></div>
<div class="side"><div>{collect}</div>{img(work/'mobile-ink.png','mobile','采集页的触控演示')}</div>
<p class="caption">右图为操作演示。页面只在本机处理笔迹，必须手动发出文件，组长才会收到。</p>
<div class="box"><h3>发出自己的文件后，等上一位的文件</h3>
<p><b>A → B → C → D → E → A</b>　箭头指向复核人。A 发给 B，B 发给 C，依次传递，E 发给 A。每人都要写一份、审一份。翻页可查自己的收发关系。</p></div>
<p class="tip"><b>中途要离开？</b> 点「导出进度备份」，保管好带 draft 的文件。回来后选原编号，在采集页导入恢复。完成 16 格后再导出 raw 送审。</p>
"""),
("复核时选自己的编号","查自己的编号。按第二列发出原件，收到第三列的文件后复核，把最后一列交给组长。",f"""
{handoff}<div class="side space" style="grid-template-columns:minmax(0,1fr) 155px"><div>{review}</div>{img(work/'mobile-review.png','mobile','隐藏原题的同伴复核演示')}</div>
<h2>遇到下载或打开问题</h2>
<div class="small"><p><b>聊天窗口点不开或下载没反应。</b> 先在原页面备份，再用 Safari 或 Chrome 打开。也可用「系统分享文件」或「复制数据」转交完整文本。复核人可粘贴导入，组长将全文以 UTF-8 编码存为 .json 文件。</p>
<p><b>准备离线使用。</b> 在浏览器中打开包内 HTML。文件预览器无法落笔时请用电脑。在线页和离线页的进度需用备份文件转移。</p></div>
<p class="tip"><b>保护原始资料。</b> 笔迹只在组内私发。等组长确认收齐，再清除共用设备的本机记录。右图为演示。</p>
""")]))
def sym(s):return '<span class="sym">'+s+'</span>'
labels=table(["分组","分辨线索","标注时注意什么"],[
[sym('∈　∉'),"属于 / 不属于","开口向右，内部有横线。后者另有一条斜杠。"],
[sym('⊂　⊆'),"子集 / 子集或相等","开口向右。观察底部是否有独立横线。"],
[sym('⊃　⊇'),"超集 / 超集或相等","开口向左。观察底部是否有独立横线。"],
[sym('∃　∄'),"存在 / 不存在","主竖线在右侧。判断有无跨过主体的斜杠。"]])
role=table(["编号","建议主责","带回一项可检查的成果","答辩前能讲清"],[
["A","统筹与主讲","分配编号，汇总五份复核件。确认研究问题、比较方案和答辩时间。","为什么做八类，哪些结论仍待验证。"],
["B","采集与标注","主持确定判别标准，核对异常和类别数，记录人工复核过程及分歧。","何时选无法辨认，如何避免筛掉难例。"],
["C","模型与训练","沿 MiniDL 跑通一个批次，复查网络维度、梯度和最佳轮次的选择。","损失如何反传，为什么单设验证集。"],
["D","投影与对照","手算一张小图的投影，检查拼接与屏蔽逻辑，复核 E2、E5、E6、C1。","如何区分投影和随机平移的效果。"],
["E","评估与写作","用预测表复算一项指标，核对两张误例，整理图注、引用与报告检查单。","正确率与宏 F1 为什么会给出不同排名。"]],"roles")
time=table(["日期","建议在组内完成的事项"],[
["12 月 26–27 日","分配编号，五人共同审定标注规则和模型比较方案。各自书写并完成同伴复核。"],
["12 月 28 日","收齐五份文件，检查分歧与重复。确定纳入规则并锁定模型，再跑自采评估。"],
["12 月 29 日","整理误例和局限，按课程模板写报告，核对代码来源和真实的 AI 交互证据。"],
["12 月 30 日","完成答辩稿和备用静态图，做一次全程计时、一次随机提问。检查投屏与字体。"],
["12 月 31 日","按通知于 14:00 开始答辩。提前进会，组内报告建议控制在 8 分 30 秒。"]],"tight")
split=table(["用途","数量","如何使用"],[["公开训练集","6,867","从官方 fold-6 训练部分按类留出验证集后，用于更新参数。"],["公开验证集","764","按类别抽取约一成，用于选训练轮次，同分时选损失较低者。"],["公开测试集","848","沿用官方该折的八类测试样本。只用于比较，不用于选轮次。"],["组内自采","目标 80","五人 × 八类 × 两轮。独立测试，只纳入符合事先规则的样本。"]],"tight")
docs.append(compose("02-项目方案与五人分工",[
("只差一笔，模型能分清吗？","拟题《基于 MiniDL 与行列投影特征融合的易混淆手写数学符号识别研究》",f"""
<div class="cover"><b>研究问题</b>　输入一张只含一个符号的手写图，预测它属于八类中的哪一类。与纯卷积网络相比，加上每行、每列的墨迹分布，能否减少漏看横线和斜杠造成的错误？</div>
<h2>先统一八种字形的判别规则</h2>
{labels}
<p class="caption">这里按字形分类。不同教材对集合符号的记法有差异，标注时以页面展示的线条为准。</p>
<h2>公开库承担训练，组员笔迹检验跨来源表现</h2>
{split}
<p class="caption">公开数据来自 <a href="https://zenodo.org/records/259444">Martin Thoma 发布的 HASYv2</a>。表中仅统计指定八类的第六折，合计 8,479 张。</p>
<h2>正式收件前先由全组确认</h2>
<p>复核人只看笔迹。与提示不符、无法辨认、像素完全重复的样本单列，报告总数、原因与最终各类数量。清晰但写法少见的样本照常保留。若某类全部被隔离，先排查采集问题并记录原因。</p>
<p class="tip"><b>小样本限制。</b> 同一个人会贡献多张图。即使收齐 80 张，也只覆盖五名书写者。保留分歧明细，避免把筛选后的结果当成全部手写输入的表现。</p>
"""),
("分好五个编号，每人认领一项工作","建议组长担任 A。每个人都要采集、复核，并能解释项目主线。",f"""
{role}
<p class="caption">以上是建议分工。实际贡献以文件、改动记录和个人说明为准，姓名、学号与得分由组内确认。</p>
<h2>从答辩时间倒排</h2>
{time}
<p class="tip"><b>目前确认的信息。</b> 课程通知写明 12 月 31 日周四 14:00 开始，每组不超过 10 分钟。前四行日期是组内建议。通知另有“周五答辩之后”的说法，最终提交时间还需看课程群更新。</p>
<div class="box small"><b>记录个人贡献。</b> 请写清自己的决定、核对的文件和发现的问题。例如 D 交投影手算对照，E 从混淆矩阵复算某类 F1。由 A 汇总，得分不预填。</div>
"""),
("从手写图到八个分类分数","下图展示使用双投影的网络。所有可训练层和优化器均用课程 MiniDL 0.2.0。",f"""
<div class="flow"><div><b>单通道图</b><br>1 × 24 × 24</div><span>→</span><div><b>两层卷积</b><br>各接激活、池化</div><span>→</span><div><b>展平</b><br>16 × 4 × 4</div><span>→</span><div><b>拼接投影</b><br>256 + 24 + 24</div><span>→</span><div><b>全连接层</b><br>304 → 64 → 8</div></div>
<h2>投影在看什么？</h2>
<p class="small">另一路直接从输入图取均值。每行沿宽度平均，得到右侧绿色条。每列沿高度平均，得到上方蓝色条。对比前两张图，观察底部横线使哪些行的墨量增加。</p>
{plot('行列投影示意')}
<p class="caption">图中为 HASYv2 训练样本，编号保留便于复查。投影能概括墨量，却会丢失笔画相接的位置。</p>
<h2>统一输入与训练设置</h2>
<p class="small">公开图反色，自采轨迹按圆头笔画栅格化。用灰度大于 32 的像素确定边界，按比例缩放，长边 20 像素，居中放进 24 × 24 画布，再除以 255。只有 E6、C1 在训练时分别沿两轴随机平移 −1、0 或 1 像素。水平翻转会改变开口方向，所以禁用。</p>
<p class="small">两次 3 × 3 无填充卷积分别输出 8 和 16 通道，均接 ReLU 和 2 × 2 最大池化。用交叉熵、Adam、学习率 0.001、批量 64 训练 20 轮，三次初始化种子为 42、137、2026。</p>
<h2>交付前按课程要求核对</h2>
<div class="small"><p><b>报告与附件。</b> 按课程模板写满 3000 字，简介到总结按 9 页以上准备。提交 PDF、答辩 PPT、核心代码和「第4组-组内评分.xlsx」（姓名、学号、承担工作、得分）。不附数据库，不用云盘。</p>
<p><b>AI 使用。</b> 现阶段 AI 已参与方案设计、网页与实验原型、运行排错、分析及文稿。学生需主导核心算法和标定规则，亲自实现、验证并说明改动。保留至少两组真实技术问答的提示词与回答截图，在专章中如实说明。不要将生成的完整代码原样交作业。</p></div>

""")]))
variants=["MLP","卷积基线","卷积 + 行投影","卷积 + 列投影","卷积 + 双投影","双投影 + 平移","卷积 + 平移"]
def fmt(d,key):
    return f"{d[key]*100:.2f} ± {d[key+'_sd']*100:.2f}"
scores=table(["组别","模型或改动","有效参数","验证宏 F1","测试正确率","测试宏 F1"],
  [[k,v,f"{d['active']:,}",f"{d['val_f1']*100:.2f}",fmt(d,'accuracy'),fmt(d,'macro_f1')] for (k,d),v in zip(results.items(),variants)],"result")
discuss=steps([
("卷积特征有没有用？看 E1 和 E2。","用卷积网络替换两层全连接网络后，测试宏 F1 增加 2.19 个百分点。两者结构都有变化，这个比较描述的是两种模型的整体差距。"),
("单独加投影有没有用？看 E2 至 E5。","只加行投影时，宏 F1 上升 0.14 个百分点。只加列投影时下降 0.10 个百分点，双投影下降 0.21 个百分点。结果不支持投影必然改善识别。"),
("E6 的变化来自哪里？再看 C1。","给 E5 加平移后，宏 F1 增加 0.47 个百分点。给 E2 加同样的平移得到 C1，也增加 0.32 个百分点。C1 的宏 F1 比 E6 高约 0.06 个百分点，三次运行不足以认定两者有稳定差距。")])
cls=table(["类别"]+[sym(x) for x in counts['labels']],
 [["训练数"]+counts["counts"]["train"],["验证数"]+counts["counts"]["val"],["测试数"]+counts["counts"]["test"],["E6 的 F1（%）"]+[f"{100*x:.2f}" for x in results['E6']['f1']]],"center tight")
agenda=table(["时间","内容","要展示的证据"],[
["0:00–0:45","为什么选这八类","给观众看一组只差一横的手写符号，请他们先判断。"],
["0:45–2:10","数据与人工标定","公布公开集划分、网页盲审方式和实际收件数、排除原因。"],
["2:10–3:45","模型与实现","展示卷积、投影和拼接，举例说明哪些参数在更新。"],
["3:45–5:40","对照实验","读懂 E2、E5、E6、C1 四行，说明追加对照的原因。"],
["5:40–7:30","错误与迁移","选两张公开误例，再讲独立自采结果和五人样本的限制。"],
["7:30–8:30","结论与分工","说明哪些假设未获支持、成员作了哪些判断、AI 如何参与。"]],"tight")
docs.append(compose("03-公开数据实验与答辩要点",[
("平移增强有帮助，双投影的收益尚不明确","HASYv2 第六折八类实验。7 种配置各训练 3 次，每次 20 轮。自采测试待收件。",f"""
{scores}
<p class="caption">指标单位为 %。验证列为三次最佳轮次的均值。测试列为三次结果的均值 ± 样本标准差，不确定性只反映初始化、批次顺序与增强随机性。每次使用相同的 848 张测试图。</p>
<h2>按三个问题读表</h2>
{discuss}
<div class="box small"><b>为什么还要补 C1？</b> E6 同时使用投影与增强。看过 E1–E6 结果后，为区分两者作用，追加了只用平移的 C1。它是探索性对照，应说明追加顺序。</div>
<p class="muted">各卷积模型都有 21,288 个参数。未用的投影维置零，可让同一种子下各层初值相同。表中有效参数扣除了只连接恒零输入的权重，E2 和 C1 均扣除 48 × 64 个。</p>
"""),
("如何判断模型有没有学会？","以 E6 为例。曲线显示三次训练的均值，阴影为一个样本标准差。绿色来自训练批次，蓝色来自每轮结束后的验证。",f"""
{plot('E6-训练曲线')}
<div class="pair space"><div><h3>前五轮提升最快</h3><p class="small">平均训练损失从 0.720 降到 0.162，验证正确率从 91.75% 上升到 97.69%。第 20 轮验证正确率约 98.47%，后期进步趋缓。</p></div><div><h3>验证曲线为什么可能更高？</h3><p class="small">训练时平移图像，且模型在一轮内不断更新。验证时用轮末参数和原图。这两条线的测量条件不同，不能仅凭高低断言数据泄漏。</p></div></div>
<h2>八类样本数量相差很大</h2>
{cls}
<p class="caption">末行为 E6 在固定测试集上三次运行的逐类 F1 均值。每一列都是同一个类别。</p>
<p><b>为什么重点看宏 F1？</b> 测试集有 230 张 {sym('∈')}，却只有 31 张 {sym('∄')}。正确率把每张图视作一票。宏 F1 先算每个类别的 F1，再对八个分数等权平均，能让小类别的错误更显眼。</p>
<p class="tip"><b>选哪一轮？</b> 按验证集宏 F1 最高、并列时验证损失最低选择。E6 的三个种子 42、137、2026 分别选中第 19、18、20 轮。训练仍到第 20 轮，评估时重新载入入选权重。</p>
"""),
("20 次误判里，有几次只差一笔？","固定看 E6、种子 42、第 19 轮。848 张中预测正确 828 张，正确率 97.64%。以下都是这一次运行的整数计数，便于逐图核查。",f"""
<div class="row">{plot("E6-42-混淆矩阵","matrix")}<div class="rightnotes">
<h3>先读一行</h3><p>真实类别看行，预测看列。空格为 0，绿色是命中，橙色是误判。真实为 {sym('∄')} 的 31 张里，28 张正确，2 张被认成 {sym('∉')}，1 张被认成 {sym('∃')}。</p>
<h3>再合并两个方向</h3><p>四对预设易混符号各有 0、4、2、4 次组内互错，共 10 次。其余 10 次跨越符号对，例如 {sym('⊆')} 被认成 {sym('∈')}，只看横线或斜杠还不够。</p>
<h3>手算一项指标</h3><p>对 {sym('∄')}，真阳性 28，假阳性和假阴性各 3。F1 = 56 ÷ (56 + 3 + 3)，约为 90.32%。</p>
</div></div>
<h2>回到具体的输入图</h2>
{plot("E6-42-误例选读")}
<p class="caption">每幅上方按“数据集标签 → 模型预测”排列，下方是 HASYv2 原始编号。图像为实际输入的反色显示。</p>
<p class="small"><b>v2-62889 的底横很短。</b> 图中右下角只剩一小段线，模型把它判成没有底横的符号。可以回看原图，检查缩放前后这条线保留了多少。仅凭预测无法确定是哪一层失去了信息。</p>
<p class="small"><b>v2-129588 能看到明显斜线。</b> 数据集标为 {sym('∃')}，模型判为 {sym('∄')}。这是值得独立复核的标签疑点。保留原测试标签和误判计数，不能为了提升分数改动测试答案。</p>
<p class="small"><b>v2-130572 有多条笔画交叠。</b> 模型识别到另一种带斜杠的符号。可以让两人先独立描述开口和竖线位置，再对照原标签，区分笔形歧义与模型错误。</p>
"""),
("怎样在 8 分半里讲清实验？","以下为排练建议，预留 90 秒给切换和提问。收齐自采数据后再补真实结果。",f"""
{agenda}
<h2>三道最值得练的追问</h2>
<div class="faq small">
<p><b>为什么卷积之外还要投影？</b> 横线会在特定行形成墨量峰值。投影容易解释，但两张 2 × 2 图里，黑点分别占据主对角线和副对角线时，每行每列的平均值都相同。它保留不了全部空间关系，所以仍保留卷积分支。</p>
<p><b>为什么不把 80 张也加入训练？</b> 手机手写的线宽和姿态可能与公开库不同。预留这一批才能检查跨来源表现。先确定排除规则和模型，再统一评估。报告每人有效数量与正确数，避免用同一批数据反复调参。</p>
<p><b>验证宏 F1 最好的 C1 就是最终答案吗？</b> 它在这次划分上表现可取，但属于后加的探索性对照。单折和三个种子无法证明普遍优势。若 C1 与 E6 的自采排名反转，应同时报告，并从笔形和样本量解释局限。</p>
</div>
<h2>资料与出处</h2>
<div class="ref">
<p><b>数据。</b> Martin Thoma，<a href="https://arxiv.org/abs/1701.08380">The HASYv2 dataset</a>，2017。<a href="https://zenodo.org/records/259444">Zenodo 原始发布页</a>提供数据和引用信息。本组只做八类单折实验，不能与完整基准直接排名。</p>
<p><b>方法。</b> <a href="https://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf">LeCun 等，文档识别中的梯度学习，1998</a>。<a href="https://repository.ukim.mk/server/api/core/bitstreams/6134bfcb-fb3e-489b-9ba9-ec077631cf4d/content#page=3">Gorgevik 与 Cakmakov，2005，图 2(b)</a> 讨论数字投影特征。本组只借鉴行列统计思路。优化器参见 <a href="https://arxiv.org/abs/1412.6980">Kingma 与 Ba，Adam</a>。</p>
<p><b>组内复查。</b> 汇总表见 成果/public/summary.csv。逐图结果见 E6_42.csv。第 2 页曲线来自 成果/runs 下三个 E6 目录的 history.json。框架来自助教提供的 MiniDL-Base。</p>
</div>
<p class="tip"><b>讲清已知边界。</b> 公开数据按图像划分，未验证书写者完全分离。自采结果只描述本组成员的手写表现。切勿将网页演示轨迹作为自采实测数据。</p>
""")]))
