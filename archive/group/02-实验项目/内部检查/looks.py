from playwright.sync_api import sync_playwright
from pathlib import Path
base=Path(__file__).resolve().parent
with sync_playwright() as p:
 b=p.chromium.launch(channel="chrome",headless=True)
 for w,h,f in [(390,844,'mobile'),(1260,920,'desk'),(320,640,'small')]:
  a=b.new_page(viewport=dict(width=w,height=h),has_touch=w<500,is_mobile=w<500,device_scale_factor=1)
  a.on('pageerror',lambda err:print(err))
  a.goto((base.parent/'采集站/dist/index.html').as_uri())
  a.screenshot(path=base/(f+'.png'),full_page=True)
  print(a.evaluate('[document.body.scrollWidth,innerWidth,innerHeight]'))
 b.close()
