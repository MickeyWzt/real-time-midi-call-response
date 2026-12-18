"""Bounded local takes. A variation replaces the last musical decision on a branch.
Auditions in the library can start afresh. Each branch has its own small memory.
No input samples are kept as themes or used by the performance renderer.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import OrderedDict
import io,threading,secrets,time
from pathlib import Path
import numpy as np
from .engine import TAKES,Context,respond,read_audio,wav,join
from .library import sample
from .live import Live,devices
from . import calibration
from .musicbook import MusicBook

def peaks(x,n=1780):
    if x is None or len(x)<1:return []
    step=max(1,len(x)//n)
    if x.ndim>1:x=x.mean(axis=-1)
    # Mean absolute phase would hide quiet articulations in a sustained chord.
    return [float(v) for v in np.round(np.maximum.reduceat(abs(x),np.arange(0,len(x),step)),5)]

@dataclass
class Take:
    number:int
    result:object
    before:Context
    after:Context
    source:str|None
    old:np.ndarray|None=None
    gap:float=0.
    saved:Path|None=None
    @property
    def size(self):
        return self.result.audio.nbytes+self.result.reply.nbytes+(self.old.nbytes if self.old is not None else 0)
    def entry(self):
        r=self.result
        return dict(id=self.number,title=r.name,turn=r.plan.intent.turn,seed=r.plan.seed,
                    seconds=round(len(r.audio)/r.rate,2),live=r.live is not None,key=r.plan.key,
                    source=self.source,exported=self.saved is not None)
    def audio(self,name):
        if name in ('legacy','prior'):
            if self.old is None:raise ValueError('此录音没有原版对照。')
            if name=='legacy':return self.old
            return join(self.result.audio,self.old,self.result.rate,self.gap)
        return self.result.track(name)

class Studio:
    def __init__(self,takes=TAKES):
        self.live=Live()
        self.lock=threading.RLock()
        self.operation=threading.Lock()
        self.revision=0;self.number=0
        self.current=None
        self.takes=Path(takes)
        self.book=MusicBook(None if self.takes==TAKES else self.takes/'library')
        self.token=secrets.token_hex(24)
        self.last_seen=time.monotonic()
        self.has_client=False
        self.history=OrderedDict()
        self.context=Context()
        self.reference=None
        self.recorder=None
        self.draft=None
        self.abort=threading.Event()
        self.quitting=False

    def _accept(self,result,source=None,old=None,gap=0.,before=None):
        with self.lock:
            if before is None:before=self.context
            self.number+=1
            self.context=result.commit(before)
            take=Take(self.number,result,before,self.context,source,old,gap)
            self.history[take.number]=take
            self.current=take
            self.revision+=1
            while (len(self.history)>32 or sum(t.size for t in self.history.values())>188*1024**2) and len(self.history)>1:
                self.history.popitem(last=False)

    def _check(self,revision):
        with self.lock:
            if revision!=self.revision or self.current is None:raise ValueError('音轨已更新，请重新选择。')
            return self.current

    def describe(self):
        with self.lock:
            take=self.current
            result=dict(revision=self.revision,loaded=take is not None,count=self.context.count,book=self.book.summary(),
                        reference=calibration.details(self.reference) if self.reference else None,
                        locked=self.reference is not None,history=[t.entry() for t in reversed(self.history.values())])
        if take is not None:
            r=take.result
            result.update(r.describe(False))
            result.update(id=take.number,source=take.source,legacy=take.old is not None,
                        saved=str(take.saved or ''),peaks=dict(input=peaks(r.audio),reply=peaks(r.reply),
                        legacy=peaks(take.old)),legacy_at=len(r.audio)/r.rate+take.gap,
                        legacy_seconds=(len(take.old)/r.rate if take.old is not None else 0.))
        return result

    def media(self,track,revision):
        take=self._check(revision)
        if track=='rig-test':
            from .earmatch import audition
            if not self.operation.acquire(False):raise ValueError('工作室正在忙，请稍候。')
            try:
                if self.live.stream is not None:raise ValueError('请先停止现场合奏。')
                x,sr=audition(take.result)
                self._check(revision)
                return wav(x,sr,'PCM_16')
            finally:self.operation.release()
        return wav(take.audio(track),take.result.rate,'PCM_16')

    def status(self):
        with self.lock:
            rec=self.recorder
            if self.draft and self.draft['expires']<time.monotonic():
                self.draft=None
        return dict(revision=self.revision,book=self.book.summary(),calibrating=rec.meter if rec else None,**self.live.snapshot())

    def _draft(self, token):
        d=self.draft
        if not d or token!=d['id'] or d['expires']<time.monotonic() or d['revision']!=self.revision:
            raise ValueError('试音已过期，请重新提取。')
        return d

    def preview(self, token, voice):
        with self.lock:
            return self._draft(token)['clips'][voice]

    def _prepare_tone(self, path, opts, body):
        def check():
            if self.abort.is_set():
                raise ValueError('已取消校准。')
        rev=int(opts.get('rev',-1))
        if rev!=self.revision:raise ValueError('本场已更新，请重新校准。')
        with self.lock:self.draft=None
        if path=='/api/calibrate':
            x,sr=read_audio(io.BytesIO(body),max_seconds=calibration.MAX_SECONDS)
        else:
            dev=next((a for a in devices() if a['kind']=='input' and a['index']==int(opts['input'])),None)
            if dev is None:raise ValueError('请选择可用的吉他输入。')
            check()
            rec=calibration.Recorder()
            with self.lock:self.recorder=rec
            try:
                x,sr=rec.capture(dev,int(opts['channel']),self.abort)
            finally:
                with self.lock:self.recorder=None
        check()
        p,_=calibration.prepare(x,sr,str(opts.get('family','auto')),check)
        clips={k:wav(y,48000,'PCM_16') for k,y in calibration.audition(p,check).items()}
        clips['original']=wav(x,sr,'PCM_16')
        token=secrets.token_hex(12)
        with self.lock:
            check()
            self.draft=dict(id=token,revision=rev,profile=p,clips=clips,expires=time.monotonic()+600)
        return dict(draft=token,**calibration.details(p))

    def _file(self,path,opts,body):
        mode=str(opts.get('mode','answer'));seed=int(opts.get('seed',0))
        before=self.context if str(opts.get('continue','')).lower()=='true' else Context()
        source=old=events=analysis=None;gap=0.
        if path=='/api/sample':
            source=str(opts['id'])
            x,s,old,title,meta=sample(source)
            gap=max(0.,float(meta.get('reply_at',0))-len(x)/s)
            if opts.get('original') is True:
                mode=meta.get('mode','answer');seed=int(meta.get('seed',0))
        elif path=='/api/upload':
            x,s=read_audio(io.BytesIO(body))
            title=Path(str(opts.get('name','吉他录音'))).stem[:96] or '吉他录音'
        elif path=='/api/revisit':
            x,s,title=self.book.read(opts['rig'],opts['item'])
        elif path=='/api/vary':
            prev=self._check(int(opts.get('rev',-1)))
            r=prev.result
            x,s,title,events,analysis=r.audio,r.rate,r.name,r.events,r.analysis
            source,old,gap=prev.source,prev.old,prev.gap
            before=prev.before
        else:raise ValueError('没有此操作。')
        pacing=str(opts.get('pacing','natural'))
        if pacing=='manual':pacing='natural'
        take=respond(x,s,mode,seed,name=title,context=before,tone=str(opts.get('tone','auto')),
                     pacing=pacing,reference=self.reference,events=events,cancelled=self.abort.is_set,completed=True,
                     support=str(opts.get('support','')).lower()=='true',
                     personal=self.book.memory if source is None else None)
        if analysis is not None:take.analysis=analysis.copy()
        if self.abort.is_set():raise ValueError('已取消接句。')
        if path=='/api/upload' and self.book.owner and self.book.owner['imports']:
            self.book.save(title,x,s,take.observation,profile=take.measured_profile,events=take.events)
        self._accept(take,source,old,gap,before)
        return self.describe()

    def command(self,path,opts,body=b''):
        # Stopping playback never waits on file I/O or model work.
        if path=='/api/stop':
            self.abort.set()
            self.live.stop()
            return self.status()
        if path=='/api/gain':return self.live.set_gain(opts['gain'])
        if path=='/api/drum-gain':return self.live.drum_level(opts['volume'])
        if path=='/api/end-calibration':
            with self.lock:
                if self.recorder:self.recorder.done.set()
            return {}
        if path=='/api/discard-tone':
            with self.lock:
                if self.draft and self.draft['id']==opts.get('draft'):self.draft=None
            return {}
        if path=='/api/finish':
            self.live.turn_now()
            return self.status()
        if not self.operation.acquire(blocking=False):raise ValueError('正在处理上一句，请稍等。')
        try:
            self.abort.clear()
            if path=='/api/devices':return dict(devices=devices())
            if path=='/api/start':
                with self.lock:
                    current=self.context if opts.get('continue') is True else Context()
                def add_live(r):
                    nonlocal current
                    self._accept(r,before=current)
                    current=self.context
                    if r.observation is not None:
                        self.book.save(r.name,r.audio,r.rate,r.observation,background=True,
                                       profile=r.measured_profile,events=r.events)
                self.live.start(opts,add_live,current,self.reference,book=self.book)
                return self.status()
            if path=='/api/save':
                take=self._check(int(opts.get('rev',-1)))
                if not take.saved:take.saved=take.result.save(self.takes)
                return dict(folder=str(take.saved))
            if self.live.stream is not None:raise ValueError('请先停止现场合奏。')
            if path=='/api/book':
                self.book.edit(opts)
                switching=opts.get('action') in ('create','select','delete')
                if switching:self.live.clear()
                with self.lock:
                    if switching:
                        self.current=self.reference=self.draft=None
                        self.history.clear()
                        self.context=Context()
                    self.revision+=1
                return self.describe()
            if path in ('/api/calibrate','/api/record-tone'):
                return self._prepare_tone(path,opts,body)
            if path=='/api/use-tone':
                with self.lock:
                    chosen=self._draft(opts.get('draft'))['profile']
                    variant=opts.get('variant','new')
                    if variant not in ('old','new'):raise ValueError('请选择试音版本。')
                    if variant=='old':
                        chosen=replace(chosen,reference_tone=replace(chosen.reference_tone,mirror=()))
                    self.reference=chosen
                    self.draft=None
                    self.revision+=1
                return self.describe()
            if path=='/api/export':
                return dict(folder=str(self.live.save_session(self.takes)))
            if path=='/api/select':
                with self.lock:
                    self.current=self.history[int(opts['id'])]
                    self.context=self.current.after
                    self.revision+=1
                return self.describe()
            if path=='/api/pin':
                with self.lock:
                    rev=int(opts.get('rev',-1))
                    if rev!=self.revision:raise ValueError('音轨已更新，请重新选择。')
                    self.reference=self._check(rev).result.profile if opts.get('lock') is True else None
                    self.draft=None
                    self.revision+=1
                return self.describe()
            if path=='/api/clear':
                self.live.clear()
                with self.lock:
                    self.reference=self.current=self.draft=None
                    self.context=Context()
                    self.history.clear()
                    self.revision+=1
                return self.describe()
            try:return self._file(path,opts,body)
            except InterruptedError:raise ValueError('已取消接句。') from None
        finally:self.operation.release()
