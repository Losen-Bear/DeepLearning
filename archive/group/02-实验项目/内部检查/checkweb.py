"""Synthetic pointer and file checks. No generated record enters the project data."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import json,sys
base=Path(__file__).resolve().parent
fake=base/'synthetic-qa-only'
fake.mkdir(exist_ok=True)
errors=[]
with sync_playwright() as p:
 b=p.chromium.launch(channel='chrome',headless=True)
 a=b.new_page(viewport={'width':390,'height':844},accept_downloads=True,is_mobile=True,has_touch=True)
 a.set_default_timeout(5000)
 a.on('pageerror',lambda e:(print(e),errors.append(str(e))))
 a.on('dialog',lambda e:e.accept())
 url=sys.argv[1] if len(sys.argv)>1 else (base.parent/'采集站/dist/index.html').as_uri()
 a.goto(url)
 def click(key):a.locator('[data-do="'+key+'"]:visible').first.tap()
 a.on("console",lambda m:print(m.text[:200]));a.evaluate("""['pointerdown','pointerup','click'].forEach(t=>document.addEventListener(t,e=>console.log(t,e.target.tagName,e.target.id,e.clientX,e.clientY,e.target.closest('button')?.dataset.do,active),true))""")
 click('who');click('idA')
 a.screenshot(path=base/'mobile-start.png')
 cdp=a.context.new_cdp_session(a)
 def touch(kind,x=None,y=None):
  cdp.send('Input.dispatchTouchEvent',{'type':'touch'+kind,'touchPoints':[] if x==None else [{'x':x,'y':y,'id':1}]})
 def ink(i):
  q=a.locator('#pad').bounding_box()
  def drawline(pts):
   for n,(x,y) in enumerate(pts):touch('Start' if n==0 else 'Move',q['x']+x*q['width'],q['y']+y*q['height'])
   touch('End')
  drawline([(.78,.21+i*.004),(.43,.21),(.29,.27),(.22,.4),(.21,.52),(.25,.66),(.36,.74),(.75,.75)])
  if not i:drawline([(.21,.5),(.42,.51),(.73,.51)])
 def download():
  with a.expect_download() as d:click('dl')
  out=fake/d.value.suggested_filename;d.value.save_as(out);click('close')
  return out
 ink(0);click('undo');assert a.evaluate('stroke.length===1');click('clear');assert a.locator('#save').is_disabled()
 ink(0);a.reload();assert a.locator('#save').is_enabled()
 a.screenshot(path=base/'mobile-ink.png')
 click('export');draft=download();assert json.loads(draft.read_text())['kind']=='draft'
 click('reset');click('import');a.set_input_files('#file',draft);assert a.locator('#save').is_enabled()
 click('save')
 for i in range(1,16):
  ink(i);click('save');a.wait_for_timeout(130);print(i,a.evaluate('[state.at,count(),stroke.length,active,valid(stroke),window.scrollY]'),flush=True)
 a.screenshot(path=base/'mobile-out.png')
 raw=download();obj=json.loads(raw.read_text());assert obj['kind']=='raw' and len(obj['samples'])==16
 click('review');click('import');a.set_input_files('#file',raw);a.wait_for_function("document.getElementById('err').innerText.includes('不能复核')")
 click('close');click('who');click('idB');click('import');a.locator('#paste').fill('{}');click('readpaste');assert a.inner_text('#err')
 a.set_input_files('#file',raw);a.locator('#preview').wait_for()
 for i in range(16):
  if i==2:a.reload();click('review')
  j=a.evaluate('rev.order[rev.at]')
  if i==0:a.screenshot(path=base/'mobile-review.png')
  k=a.evaluate('ORDER[rev.order[rev.at]]')
  click('unclear' if j==1 else 'label'+str((k+int(j==2))%8))
  a.wait_for_timeout(310)
 assert a.evaluate('rev.at')==16
 click('export');f=download()
 x=json.loads(f.read_text())
 assert x['reviewer']=='B' and x['writer']=='A' and x['labels'][1]=='unclear'
 assert sum(s['expected']==lab for s,lab in zip(x['samples'],x['labels']))==14
 print('Exported',f.name,'Correct mapping; accessible self/invalid-file validation, resume, undo, clear, raw, draft, mismatch, unclear passed.')
 print('Errors:',errors)
 assert not errors
 b.close()
