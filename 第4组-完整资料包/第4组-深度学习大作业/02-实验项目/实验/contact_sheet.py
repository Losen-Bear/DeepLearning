"""Local, self-contained inspection page. Only whitelisted IDs and labels are rendered."""
import base64
from io import BytesIO
from html import escape
from PIL import Image
from prepare import SYMS


def contact_sheet(entries, summary, output):
    cards = []
    for e in entries:
        buf = BytesIO()
        Image.fromarray(255 - e["img"]).save(buf, format="PNG")
        image = base64.b64encode(buf.getvalue()).decode("ascii")
        reason = "、".join(e["reasons"])
        cards.append(f"""<article class="{'hold' if reason else 'ok'}">
        <div><b>{escape(e['id'])}</b><small>由 {escape(e['reviewer'])} 复核</small></div>
        <img src="data:image/png;base64,{image}" alt="{escape(e['id'])} 的标准化笔迹">
        <div>提示 <strong>{SYMS[e['target']]}</strong>　判为 <strong>{escape(e['answer'])}</strong></div>
        <p>{escape(reason) or '通过'}</p></article>""")
    n = summary["received"]
    k = summary["accepted"]
    missing = "、".join(summary["missing"]) or "无"
    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
    <title>组内收件核对 · 第 4 组</title>
    <style>
    *{{box-sizing:border-box}}body{{font:16px/1.6 'Microsoft YaHei','Segoe UI Symbol',sans-serif;color:#163432;max-width:1260px;margin:auto;padding:22px;background:#f5f8f7}}
    h1{{font-size:26px;line-height:1.3}}main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(172px,1fr));gap:13px;margin-top:20px}}
    article{{background:white;border:1px solid #d6e3df;border-radius:13px;padding:12px;break-inside:avoid;text-align:center}}
    article div:first-child{{display:flex;justify-content:space-between;align-items:center}}small{{color:#496661}}article img{{display:block;width:112px;height:112px;margin:10px auto;image-rendering:pixelated}}
    article p{{margin:7px 0 0;color:#006e60;font-size:14px}}.hold{{background:#fff4eb;border-color:#be532a}}.hold p{{color:#983518}}
    label{{cursor:pointer;font-weight:bold;color:#00675b}}input{{width:18px;height:18px;vertical-align:middle}}#hold:checked~main .ok{{display:none}}
    @media(max-width:460px){{body{{padding:12px;font-size:14px}}main{{grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}}article{{padding:7px}}}}
    </style><body>
    <h1>第 4 组 · 收件核对</h1>
    <p>共收到 <b>{n}</b> 份笔迹，通过 <b>{k}</b> 份，隔离 <b>{n-k}</b> 份。缺少书写者　{missing}。提示与盲审一致率 {summary['agreement']:.2%}。</p>
    <p>按书写者和题号排列，显示 24 × 24 输入图的反色放大图。请在查看模型预测前核查分歧。此文件包含组内笔迹，只在本地保留。</p>
    <input type="checkbox" id="hold"><label for="hold"> 只看被隔离的样本</label>
    <main>{''.join(cards)}</main></body></html>"""
    (output/"笔迹核对.html").write_text(body, encoding="utf8")

