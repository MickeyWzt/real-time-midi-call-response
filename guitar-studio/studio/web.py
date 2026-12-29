"""Local-only UI for files and explicit, opt-in full-duplex operation."""
from __future__ import annotations

import hmac
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit, parse_qs
import webbrowser

import numpy as np

from .engine import ROOT, TAKES, read_audio, respond, wav, warmup
from .library import sample, catalog
from .live import Live, devices

STATIC=ROOT/'ui'
ASSETS={'/':('index.html','text/html; charset=utf-8'),
        '/studio.css':('studio.css','text/css; charset=utf-8'),
        '/studio.js':('studio.js','text/javascript; charset=utf-8')}


class Studio:
    def __init__(self,takes=TAKES):
        self.live=Live()
        self.lock=threading.RLock()
        self.operation=threading.Lock()
        self.revision=0
        self.result=None
        self.source=None
        self.legacy=None
        self.takes=Path(takes)
        self.token=secrets.token_hex(24)
        self.last_seen=time.monotonic()
        self.has_client=False
        self.saved=None

    def accept(self,result,legacy=None,source=None):
        with self.lock:
            self.result=result
            self.revision+=1
            self.legacy=legacy
            self.source=source
            self.saved=None
            return self.describe()

    def describe(self):
        with self.lock:
            if self.result is None:
                return dict(revision=self.revision,loaded=False)
            r=self.result.describe(False)
            r.update(revision=self.revision,loaded=True,source=self.source,legacy=self.legacy is not None,
                     saved=str(self.saved) if self.saved else None)
            return r

    def media(self,k,rev):
        with self.lock:
            if rev!=self.revision or self.result is None:
                raise ValueError('音轨已更新，请重新选择。')
            x=self.result.track(k) if k!='legacy' else self.legacy
            if x is None:
                raise ValueError("此录音没有上版对照。")
            return wav(x,self.result.rate,'PCM_16')

    def command(self,path,opts,body):
        # Stopping never waits for a file upload or synthesis.
        if path=='/api/stop':
            self.live.stop()
            return self.live.snapshot()
        if path=='/api/gain':
            return self.live.set_gain(opts['gain'])
        if path=='/api/finish':
            self.live.turn_now()
            return self.live.snapshot()
        if not self.operation.acquire(blocking=False):
            raise ValueError('正在处理上一句，请稍等。')
        try:
            if path=='/api/devices':
                return {'devices':devices()}
            if path=='/api/start':
                self.live.start(opts,self.accept)
                return self.live.snapshot()
            if path=='/api/save':
                with self.lock:
                    if not self.result or self.revision!=int(opts.get('rev',-1)):
                        raise ValueError('请选中一段有效回应。')
                    if not self.saved:
                        self.saved=self.result.save(self.takes)
                    return {'folder':str(self.saved)}
            if self.live.stream is not None:
                raise ValueError('请先结束现场接句。')
            seed=int(opts.get('seed','0'))
            mode=opts.get('mode','answer')
            if path=='/api/sample':
                key=opts.get('id','acoustic')
                x,s,old,title=sample(key)
                return self.accept(respond(x,s,mode,seed,name=title),old,key)
            if path=='/api/upload':
                x,s=read_audio(io.BytesIO(body))
                title=Path(str(opts.get('name','吉他录音'))).stem
                return self.accept(respond(x,s,mode,seed,name=title))
            if path=='/api/vary':
                with self.lock:
                    if self.result is None or int(opts.get('rev',-1))!=self.revision:
                        raise ValueError('请选择新的录音。')
                    r=self.result
                    return self.accept(respond(r.audio,r.rate,mode,seed,name=r.name,events=r.events),
                                       self.legacy,self.source)
            raise ValueError('未知操作。')
        finally:
            self.operation.release()


class LocalHandler(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    server_version="MusicDialogue"
    sys_version=""
    def setup(self):
        super().setup()
        self.connection.settimeout(25.)

    def send(self,code,data,kind='application/json; charset=utf-8'):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def handle_request(self,post):
        studio=self.server.studio
        same=f'127.0.0.1:{self.server.server_port}'
        origin=self.headers.get('Origin')
        if (self.headers.get('Host')!=same or (origin and origin!='http://'+same) or
                self.headers.get('Sec-Fetch-Site') in ('cross-site','same-site')):
            self.close_connection=True
            return self.send(403,{'error':'仅本机工作室可访问。'})
        url=urlsplit(self.path)
        path=url.path
        if not post and path in ASSETS:
            name,kind=ASSETS[path]
            data=(STATIC/name).read_bytes()
            if path=='/':
                data=data.replace(b'__SESSION_KEY__',studio.token.encode('ascii'))
                studio.last_seen=time.monotonic()
            return self.send(200,data,kind)
        if path=='/favicon.ico':
            return self.send(204,b'')
        if not hmac.compare_digest(self.headers.get('X-Guitar-Session',''),studio.token):
            self.close_connection=True
            return self.send(403,{'error':'请重新打开本机工作室。'})
        studio.last_seen=time.monotonic()
        studio.has_client=True
        args={k:values[0] for k,values in parse_qs(url.query,max_num_fields=14).items()}
        if post:
            size=int(self.headers.get('Content-Length','0'))
            maxsize=48*1024*1024 if path=='/api/upload' else 8192
            if not 0<=size<=maxsize or 'Transfer-Encoding' in self.headers:
                self.close_connection=True
                return self.send(413,{'error':'录音太大，请截取 45 秒以内的片段。'})
            buf=self.rfile.read(size)
            if len(buf)!=size:
                raise ValueError('文件没有读完。')
            if path!='/api/upload' and buf:
                args=json.loads(buf)
                if not isinstance(args,dict):
                    raise ValueError('选项格式不正确。')
            return self.send(200,studio.command(path,args,buf))
        if path=='/api/status':
            return self.send(200,dict(revision=studio.revision,**studio.live.snapshot()))
        if path=='/api/init':
            return self.send(200,dict(examples=catalog(),result=studio.describe(),live=studio.live.snapshot()))
        if path=='/api/result':
            return self.send(200,studio.describe())
        if path=='/api/audio':
            data=studio.media(args.get('track','dialogue'),int(args.get('rev',-1)))
            return self.send(200,data,'audio/wav')
        return self.send(404,{'error':'未找到资源。'})

    def dispatch(self,post):
        try:
            self.handle_request(post)
        except (ConnectionResetError,ConnectionAbortedError,TimeoutError,BrokenPipeError):
            self.close_connection=True
        except (ValueError,KeyError,TypeError,RuntimeError,OSError) as exc:
            self.close_connection=True
            self.send(400,{'error':str(exc)[:240]})
        except Exception as exc:
            self.close_connection=True
            self.send(500,{'error':'未能完成操作。'+str(exc)[:160]})

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)

    def log_message(self,*args):
        pass


def make_server(port=0, takes=TAKES):
    srv=ThreadingHTTPServer(('127.0.0.1',port),LocalHandler)
    srv.daemon_threads=True
    srv.studio=Studio(takes)
    return srv


def serve(port=0,launch=True):
    warmup()
    with make_server(port) as httpd:
        address=f'http://127.0.0.1:{httpd.server_port}/'
        print('Music Dialogue Guitar 已就绪  '+address,flush=True)
        print('仅在本机运行。按 Ctrl+C 退出。',flush=True)
        if launch:
            webbrowser.open(address)
        httpd.timeout=.5
        try:
            while True:
                httpd.handle_request()
                idle=time.monotonic()-httpd.studio.last_seen
                if idle>12 and httpd.studio.live.stream is not None:
                    httpd.studio.live.stop()
                if launch and idle>(120. if httpd.studio.has_client else 360.):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            httpd.studio.live.stop()
