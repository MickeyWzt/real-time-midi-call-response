"""Headless local UI integration. No real sound input or audible playback."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import base64
import numpy as np
from tests.test_streaming import DEVICES, VirtualStream, source
import threading

from studio.web import make_server
from studio.engine import ROOT,warmup

if os.environ.get("GUITAR_PLAYWRIGHT_LIB"):
    sys.path.append(os.environ["GUITAR_PLAYWRIGHT_LIB"])
from playwright.sync_api import sync_playwright


def run():
    warmup()
    (ROOT/'data').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as temp, make_server(takes=temp) as service:
        thread=threading.Thread(target=service.serve_forever,daemon=True)
        thread.start()
        try:
            # Replace the only full-duplex stream class before the test client
            # launches. No simulated UI action can open a microphone.
            with patch('sounddevice.Stream',VirtualStream):
                run_browser(service.server_port,Path(temp),service.studio)
        finally:
            service.studio.live.stop()
            service.shutdown()
            thread.join(timeout=2.)


def run_browser(port,temp,studio):
    url=f'http://127.0.0.1:{port}/'
    report=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel=os.getenv('GUITAR_BROWSER','msedge'),headless=True,
                                  args=['--mute-audio','--disable-background-networking'])
        errors=[]
        page=browser.new_page(viewport={'width':1420,'height':920},device_scale_factor=1)
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('console',lambda msg:errors.append(msg.text) if msg.type=='error' and '400' not in msg.text else None)
        page.set_default_timeout(12000)
        try:
            page.goto(url)
            page.wait_for_selector('#play:enabled')
            page.wait_for_selector('#fret .hit.selected')
            page.screenshot(path=ROOT/'data/desktop.png',full_page=True)
            assert '木吉他六扫' in page.locator('#name').inner_text()
            page.locator('#play').click()
            page.wait_for_selector('#play[aria-label="暂停"]')
            page.keyboard.press('Space')
            page.wait_for_selector('#play[aria-label="播放"]')
            page.locator('#track').select_option('legacy')
            page.wait_for_selector('#map',state='hidden')
            page.locator('#track').select_option('reply')
            page.wait_for_selector('#map',state='visible')
            page.locator('#loop').click()
            assert page.locator('#loop').get_attribute('aria-pressed')=='true'
            page.locator('#restart').click()
            report.append('play/pause/legacy/loop')
            page.locator('button[data-id="eight-strokes"]').click()
            page.wait_for_selector('#play:enabled')
            page.locator('button[data-side="call"]').click()
            assert page.locator('#fret button').count()==8
            page.locator('#fret button').nth(4).click()
            assert 'Am' in page.locator('#gesture').inner_text()
            for mode in ('develop','space','answer'):
                page.locator(f'button[data-mode="{mode}"]').click()
                page.wait_for_selector('#play:enabled')
            page.locator('#vary').click()
            page.wait_for_selector('#play:enabled')
            assert '第 2 版' in page.locator('#source').inner_text()
            report.append('examples/tabs/modes/variation')
            page.locator('button[data-id="triple"]').click()
            page.wait_for_selector('#play:enabled')
            page.locator('button[data-side="call"]').click()
            page.wait_for_selector('#fret .pitch-line')
            assert page.locator('#fret .pitch-line').count()==3
            assert '半音' in page.locator('#gesture').inner_text()
            page.screenshot(path=ROOT/'data/contours.png',full_page=True)
            report.append('three physical strings and pitch graphs')
            # Exercise the actual drop handler in addition to the file picker.
            data=base64.b64encode((ROOT/'examples/rapid/input.wav').read_bytes()).decode('ascii')
            page.locator('#drop').evaluate("""(el,src)=>{
                const file=new File([Uint8Array.from(atob(src),c=>c.charCodeAt(0))],"快速扫弦.wav",{type:"audio/wav"});
                const dt=new DataTransfer();dt.items.add(file);
                el.dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:dt}));
            }""",data)
            page.wait_for_selector('#name:text-is("快速扫弦")')
            page.wait_for_selector('#play:enabled')
            assert '8 次' in page.locator('#aCount').inner_text()
            report.append('drag and drop')
            page.locator('#file').set_input_files(ROOT/'examples/bend/input.wav')
            page.wait_for_selector('#play:enabled')
            assert page.locator('#name').inner_text()=='input'
            assert page.locator('#legacy').is_disabled()
            page.locator('#save').click()
            page.wait_for_selector('#save:disabled')
            folder=next(temp.iterdir())
            assert sorted(p.name for p in folder.iterdir())==['dialogue.wav','input.wav','performance.json','reply.wav']
            report.append('upload/save')
            from studio.engine import wav
            from studio.library import sample as demo_sample
            pluck,sr,*_=demo_sample('acoustic')
            clipped=(pluck*2/max(abs(pluck))).clip(-1.,1.)
            page.locator('#file').set_input_files({'name':'过载录音.wav','mimeType':'audio/wav','buffer':wav(clipped,sr)})
            page.wait_for_selector('#name:text-is("过载录音")')
            page.wait_for_selector('#caption.alert:has-text("过载")')
            page.wait_for_selector('#play:enabled')
            report.append('clipping warning')
            page.locator('#file').set_input_files({'name':'bad file.wav','mimeType':'audio/wav','buffer':b'notwave'})
            page.wait_for_selector('#caption.alert')
            assert page.locator('#play').is_enabled()
            page.locator('button[data-id="acoustic"]').click()
            page.wait_for_selector('#play:enabled')
            page.locator('#help').click()
            page.wait_for_selector('dialog[open]')
            page.keyboard.press('Escape')
            page.locator('button[data-pane="live"]').click()
            page.wait_for_selector('#input option',state='attached')
            assert page.locator('#start').inner_text()=='开始听琴'
            page.screenshot(path=ROOT/'data/devices.png',full_page=True)
            report.append('error recovery/help/device inventory')
            with patch('studio.live.devices',return_value=DEVICES),patch('studio.web.devices',return_value=DEVICES):
                page.locator('#refresh').click()
                page.wait_for_selector('#input option[value="11"]',state="attached")
                page.locator('#channel').select_option('1')
                page.locator('#start').click()
                page.wait_for_selector('#endPhrase:visible')
                assert isinstance(studio.live.stream,VirtualStream)
                assert studio.live.channel==1
                page.locator('#gain').evaluate("(el)=>{el.value=21;el.dispatchEvent(new Event('input'))}")
                page.wait_for_timeout(220)
                assert abs(studio.live.gain-.21)<1.e-6
                # Inject real samples on the selected channel only. The test
                # stream never forwards the output buffers to the desktop.
                y=source('bend',48000)[:25920]
                out=np.empty((480,2),'f')
                for block in y.reshape(-1,480):
                    studio.live._callback(np.stack([block*0,block],1),out,480,None,None)
                page.wait_for_selector('#endPhrase:enabled')
                page.locator('#endPhrase').click()
                page.wait_for_timeout(180)
                studio.live._callback(np.zeros_like(out),out,480,None,None)
                page.wait_for_selector('#name:text-is("现场吉他")')
                assert studio.live.takes==1
                assert studio.result.stop_reason=='manual'
                assert studio.result.events[0].notes==(76,)
                page.keyboard.press('Escape')
                page.wait_for_selector('#endPhrase',state='hidden')
                assert studio.live.stream is None
                page.locator('#start').click()
                page.wait_for_selector('#endPhrase:visible')
                page.locator('#start').click()
                page.wait_for_selector('#endPhrase',state='hidden')
                assert studio.live.stream is None
                report.append('mock driver start/manual turn/level/escape/restart')
            page.locator('button[data-pane="file"]').click()
            page.locator('button[data-id="acoustic"]').click()
            page.wait_for_selector('#play:enabled')
            for w,h in [(1280,720),(980,768),(760,925),(390,844),(340,710)]:
                page.set_viewport_size({'width':w,'height':h})
                page.wait_for_timeout(150)
                assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), w
                if w in (390,1280):
                    page.screenshot(path=ROOT/f'data/layout_{w}.png',full_page=True)
            report.append('responsive layout')
            assert not errors,errors
            print('passed',report)
        except Exception:
            print('ERROR',errors,page.locator('#caption').text_content(),flush=True)
            page.screenshot(path=ROOT/'data/ui_failure.png',full_page=True)
            raise
        finally:
            browser.close()
    (ROOT/'reports/ui.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    run()
