"""Local-only UI for files and explicit, opt-in full-duplex operation."""
from __future__ import annotations

import hmac
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time
from urllib.parse import urlsplit, parse_qs
import webbrowser

from .engine import ROOT, TAKES, as_json, warmup
from .library import catalog
from .session import Studio

STATIC=ROOT/'ui'
ASSETS={'/':('index.html','text/html; charset=utf-8'),
        '/studio.css':('studio.css','text/css; charset=utf-8'),
        '/graphics.js':('graphics.js','text/javascript; charset=utf-8'),
        '/studio.js':('studio.js','text/javascript; charset=utf-8')}


class LocalHandler(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    server_version="Fuyin"
    sys_version=""
    def setup(self):
        super().setup()
        self.connection.settimeout(25.)

    def send(self,code,data,kind='application/json; charset=utf-8'):
        if not isinstance(data,bytes):
            data=as_json(data).encode('utf-8')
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

    def forbidden(self,message):
        self.close_connection=True
        self.send(403,{'error':message})
        # A Windows socket closed with an unread upload can reset before the
        # browser receives the 403. Finish sending first, then discard only a
        # bounded amount of pending input without parsing or storing it.
        if self.command!='POST':return
        self.wfile.flush()
        self.connection.shutdown(socket.SHUT_WR)
        budget=1536*1024
        until=time.monotonic()+.12
        self.connection.settimeout(.025)
        while budget>0 and time.monotonic()<until:
            part=self.rfile.read1(min(65536,budget))
            if not part:break
            budget-=len(part)

    def handle_request(self,post):
        studio=self.server.studio
        same=f'127.0.0.1:{self.server.server_port}'
        origin=self.headers.get('Origin')
        if (self.headers.get('Host')!=same or (origin and origin!='http://'+same) or
                self.headers.get('Sec-Fetch-Site') in ('cross-site','same-site')):
            return self.forbidden('仅本机工作室可访问。')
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
            return self.forbidden('请重新打开本机工作室。')
        studio.last_seen=time.monotonic()
        studio.has_client=True
        args={k:values[0] for k,values in parse_qs(url.query,max_num_fields=14).items()}
        if post:
            size=int(self.headers.get('Content-Length','0'))
            maxsize={'/api/upload':160*1024*1024,'/api/calibrate':40*1024*1024}.get(path,8192)
            if not 0<=size<=maxsize or 'Transfer-Encoding' in self.headers:
                self.close_connection=True
                return self.send(413,{'error':'请使用不超过 40 MB、24 秒的录音。' if path=='/api/calibrate'
                                      else '请使用不超过 160 MB、6 分钟的录音。'})
            buf=self.rfile.read(size)
            if len(buf)!=size:
                raise ValueError('文件没有读完。')
            if path not in ('/api/upload','/api/calibrate') and buf:
                args=json.loads(buf)
                if not isinstance(args,dict):
                    raise ValueError('选项格式不正确。')
            return self.send(200,studio.command(path,args,buf))
        if path=='/api/status':
            return self.send(200,studio.status())
        if path=='/api/init':
            return self.send(200,dict(examples=catalog(),result=studio.describe(),live=studio.live.snapshot()))
        if path=='/api/result':
            return self.send(200,studio.describe())
        if path=='/api/library':
            return self.send(200,studio.book.listing(args.get('page',0)))
        if path=='/api/replay':
            return self.send(200,studio.live.replay(),'audio/wav')
        if path=='/api/drums':
            from .drums import Drums,Rhythm
            from .engine import wav
            d=Drums(Rhythm.parse({**args,'enabled':True}),48000)
            return self.send(200,wav(d.audio[:round(d.period)],48000,'PCM_16'),'audio/wav')
        if path=='/api/original':
            from .engine import wav
            x,s,_=studio.book.read(args['rig'],args['item'])
            return self.send(200,wav(x,s,'PCM_16'),'audio/wav')
        if path=='/api/preview':
            return self.send(200,studio.preview(args.get('draft'),args.get('voice')),'audio/wav')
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
        print('浮音吉他工作室 2  '+address,flush=True)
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
                if launch and idle>(300. if httpd.studio.has_client else 360.) and not httpd.studio.operation.locked():
                    break
        except KeyboardInterrupt:
            pass
        finally:
            httpd.studio.live.stop()
