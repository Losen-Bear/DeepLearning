"""Render the team reading copies. Run with the same environment as 组内文档.py."""
from 组内文档 import *
import sys
with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome",headless=True)
    page=browser.new_page(viewport={"width":1000,"height":1200})
    page.emulate_media(media="print")
    for name,n in docs:
        if len(sys.argv)>1 and name[:2] not in sys.argv[1:]:continue
        page.goto((ed/(name+'.html')).as_uri())
        page.evaluate("document.fonts.ready")
        limits=page.evaluate("""Array.from(document.querySelectorAll('section')).map(s=>
        Math.floor(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom))""")
        print(name,limits,flush=True)
        target=out/(name+'.pdf')
        page.pdf(path=target,print_background=True,prefer_css_page_size=True,tagged=True,outline=True)
        with pdf.open(target) as file:
            print(len(file),"pages",sum(len(p.get_text()) for p in file),"characters",sum(len(p.get_links()) for p in file),"links")
            assert len(file)==n
            for i,pg in enumerate(file):
                pg.get_pixmap(matrix=pdf.Matrix(1.08,1.08)).save(work/f"doc-{name[:2]}-{i+1}.png")
                if name[:2]=="01" and not i:
                    pg.get_pixmap(matrix=pdf.Matrix(2,2)).save(work/"pdf-qr.png")
    browser.close()

