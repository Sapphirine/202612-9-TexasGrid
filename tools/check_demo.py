"""Exercise the actual dashboard and record visual and API checks."""
from pathlib import Path
import json
import os
import requests
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
SCREENSHOTS=ROOT/'results'/'screenshots'
SCREENSHOTS.mkdir(exist_ok=True)


def main():
    observations=[]
    for path,expected in [('/api/overview',200),('/api/series?year=2026',200),
                          ('/api/network?year=2026',200),('/api/live',200),
                          ('/api/replay?date=2026-08-28',200),('/api/replay/days',200),('/api/nodes',200),
                          ('/api/nodes/interval?timestamp=1999-01-01T00:00:00Z',404),('/api/series?year=1999',422)]:
        response=requests.get('http://127.0.0.1:8765'+path,timeout=30)
        assert response.status_code==expected,(path,response.text)
        observations.append(dict(path=path,status=response.status_code))
    errors=[]
    with sync_playwright() as p:
        # TEXASGRID_CHROME names another browser binary; without it Windows uses the installed Chrome.
        chrome=os.environ.get('TEXASGRID_CHROME') or (r'C:\Program Files\Google\Chrome\Application\chrome.exe' if os.name=='nt' else None)
        browser=p.chromium.launch(executable_path=chrome,headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto('http://127.0.0.1:8765',wait_until='networkidle')
        page.locator('#series-chart svg').wait_for()
        page.screenshot(path=str(SCREENSHOTS/'overview.png'))
        page.select_option('#year','2023')
        page.wait_for_timeout(600)
        assert '2023 is the reference' in page.locator('#matching-table').inner_text()
        page.select_option('#year','2026')
        for view in ['replay','nodes','live','network','evidence']:
            page.click(f'button[data-view="{view}"]')
            page.wait_for_timeout(500)
            if view=='replay':
                page.click('#ingest-replay')
                page.wait_for_function("document.getElementById('ingestion-result').textContent.includes('new_or_revised_rows')")
                result=json.loads(page.locator('#ingestion-result').text_content())
                assert result['retry']['new_or_revised_rows']==0
                page.click('#play-replay')
                page.wait_for_timeout(1000)
                page.locator('#replay-position').evaluate("element=>{element.value='96';element.dispatchEvent(new Event('input'))}")
            if view=='nodes':
                page.locator('#node-table table').wait_for()
                page.click('#node-latest')
                page.wait_for_timeout(500)
                assert 'USD/MWh' in page.locator('#node-metrics').inner_text()
            if view=='evidence':
                page.locator('#question').fill('Can the study prove a battery-only causal effect?')
                page.click('#ask')
                page.wait_for_function("document.getElementById('ask').disabled===false",timeout=100000)
                assert len(page.locator('#answer').inner_text())>40
            page.screenshot(path=str(SCREENSHOTS/f'{view}.png'))
        desktop_overflow=page.evaluate('document.documentElement.scrollWidth>window.innerWidth')
        page.set_viewport_size({'width':390,'height':844})
        page.click('button[data-view="overview"]')
        page.screenshot(path=str(SCREENSHOTS/'mobile.png'))
        mobile_overflow=page.evaluate('document.documentElement.scrollWidth>window.innerWidth')
        browser.close()
    assert not errors,errors
    assert not desktop_overflow
    assert not mobile_overflow
    report=dict(api_checks=observations,javascript_errors=errors,desktop_overflow=desktop_overflow,
        mobile_overflow=mobile_overflow,replay_retry_changed_rows=0,
        screenshots=SCREENSHOTS.relative_to(ROOT).as_posix())   # relative, so the record holds no local path
    (ROOT/'results'/'demo_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
