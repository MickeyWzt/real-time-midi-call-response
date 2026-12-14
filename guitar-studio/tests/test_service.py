"""Exercise the same loopback API as the desktop, without starting the microphone."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

from studio.web import make_server
from studio.engine import ROOT


class Service(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.takes=Path(t.name)
        self.s=make_server(takes=t.name)
        self.thread=threading.Thread(target=self.s.serve_forever,kwargs={'poll_interval':.05},daemon=True)
        self.thread.start()

    def tearDown(self):
        self.s.shutdown()
        self.s.server_close()
        self.thread.join(2.)

    def request(self,path,payload=None,expected=200,**headers):
        c=http.client.HTTPConnection('127.0.0.1',self.s.server_port,timeout=12.)
        try:
            h={'X-Guitar-Session':self.s.studio.token,**headers}
            if isinstance(payload,dict):
                payload=json.dumps(payload).encode()
            c.request('GET' if payload is None else 'POST',path,payload,headers=h)
            v=c.getresponse()
            buf=v.read()
            self.assertEqual(v.status,expected,buf[:280])
            if 'json' in v.getheader('Content-Type',''):
                return json.loads(buf)
            return buf
        finally:
            c.close()

    def test_local_only(self):
        self.assertEqual(self.s.server_address[0],'127.0.0.1')
        self.assertIn(self.s.studio.token.encode(),self.request('/'))
        self.request('/api/init',expected=403,**{'X-Guitar-Session':''})
        self.request('/api/start',{},403,Origin='http://invalid.example')
        self.request('/api/devices',{},403,Host='external.invalid')
        self.assertFalse(self.request('/api/init')['result']['loaded'])
        self.assertEqual(self.request('/api/status')['state'],'idle')
        self.assertIsNone(self.s.studio.live.stream)
        self.assertEqual(list(self.takes.iterdir()),[])

    def test_file_transaction_and_revision(self):
        r=self.request('/api/sample',dict(id='acoustic'))
        self.assertTrue(r['legacy'])
        self.assertEqual(self.request('/api/audio?track=legacy&rev=1')[:4],b'RIFF')
        self.request('/api/upload?name=invalid.wav',b'not a sound file',400)
        self.assertEqual(self.request('/api/result')['revision'],r['revision'])
        raw=(ROOT/'examples/drive/input.wav').read_bytes()
        b=self.request('/api/upload?name=drive.wav',raw)
        self.assertEqual(b['name'],'drive')
        self.assertFalse(b['legacy'])
        self.request('/api/audio?track=legacy&rev=1',expected=400)
        self.assertEqual(self.request('/api/audio?track=reply&rev=2')[:4],b'RIFF')
        v=self.request('/api/vary',dict(rev=b['revision'],mode='space',seed=42))
        self.assertEqual(v['mode'],'space')
        self.assertEqual(b['call'],v['call'])
        self.request('/api/save',dict(rev=1),400)
        self.assertEqual(list(self.takes.iterdir()),[])
        folder=self.request('/api/save',dict(rev=v['revision']))
        self.assertEqual(folder,self.request('/api/save',dict(rev=v['revision'])))
        self.assertEqual(len(list(self.takes.iterdir())),1)
        self.assertTrue((Path(folder['folder'])/'dialogue.wav').exists())
        self.assertEqual(self.request('/api/stop',{})['state'],'idle')
