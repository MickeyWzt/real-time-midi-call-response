"""Keep inference and sample rendering off the duplex device callback.

A player consumes x[k] and stages y[k+1]. The callback plays y[k] with a
fixed, selectable extra delay of zero or one block. A missed block is never
replayed later, so a late ornament cannot reappear after a role change.
"""
from __future__ import annotations
from copy import copy
from queue import SimpleQueue
from threading import Thread,Event
import time
import numpy as np
from fy.live import Monitor
from fy.ear import SR,HZ,BLOCK

CAPACITY=8

class Resonance:
    """Read ahead on the six already-rendered strings, without advancing them.

    No decoder, incoming audio, random draws or deferred ornaments are used.
    The output includes already committed attacks at their original positions.
    A second gap can keep the same strings. In a third consecutive gap these
    strings must fade out. A future decision to pick a note cannot be guessed.
    """
    def __init__(self,duet,convert,frames,edge):
        self.origin=duet.output
        self.strings=copy(self.origin)
        self.room=copy(duet.chamber)
        self.conversion=copy(convert)
        if self.room is not None:
            self.room.history=np.empty_like(duet.chamber.history)
            self.room.last=np.empty_like(duet.chamber.last)
        if convert:self.conversion.last=np.empty_like(convert.last)
        self.pcm=np.zeros((CAPACITY,3,frames),'f')
        self.end=np.ones(frames)
        self.end[edge:]=np.cos(np.linspace(0.,np.pi/2,frames-edge))**2
        self.end=self.end.astype('f')
        self.valid=[-1]*CAPACITY
        self.identical=[[False,False] for _ in range(CAPACITY)]

    def render(self):
        signal=np.tanh(self.strings.block(BLOCK)*.88)
        if self.room is not None:signal=self.room.step(signal)
        if self.conversion:signal=self.conversion(signal)
        return signal

    def remember(self,mon,index):
        j=index%CAPACITY
        self.strings.cursor=self.origin.cursor
        self.strings.voices=self.origin.voices.copy()
        if self.room is not None:
            self.room.history[:]=mon.duet.chamber.history
            self.room.last[:]=mon.duet.chamber.last
        if self.conversion:self.conversion.last[:]=mon.convert_out.last
        for wave in self.pcm[j]:
            np.multiply(self.render(),mon.gain,out=wave)
        self.valid[j]=index

    def wipe(self):
        self.pcm.fill(0.)
        self.strings.voices={}

class BufferedMonitor(Monitor):
    def __init__(self,duet,gain,rate=SR,channel=1,*,extra=1,measure=False):
        super().__init__(duet,gain,rate,channel)
        if extra not in (0,1):raise ValueError('extra blocks must be 0 or 1')
        self.extra=extra
        self.readback=np.zeros((CAPACITY,self.frames),'f')
        self.pending_in=np.empty_like(self.readback)
        self.ready=[-1]*CAPACITY
        self.completed=0
        self.jobs=SimpleQueue()
        self.worker=None
        self.error=None
        self.starved=0
        self.bridged=0
        self.faded=0
        self.bridge=None
        self.depth=0
        self.recover=False
        self.sample=0.
        self.attack=np.sin(np.linspace(0,np.pi/2,max(10,round(rate*.003))))**2
        self.release=(1.-self.attack).astype('f')
        self.attack=self.attack.astype('f')
        self.measure=measure
        self.events=[] if measure else None
        self.drops=[] if measure else None
        self.cpu_max=0.
        self.cpu_over=0
        self.ringout=(Resonance(duet,self.convert_out,self.frames,len(self.attack))
                      if hasattr(duet,'output') and hasattr(duet,'chamber') else None)
        self._put(extra,duet.pending)

    def _put(self,index,x):
        if self.convert_out:x=self.convert_out(x)
        j=index%CAPACITY
        np.multiply(x,self.gain,out=self.readback[j])
        r=self.ringout
        if r is not None:
            for d in range(2):
                prev=(index-1-d)%CAPACITY
                r.identical[prev][d]=(index>self.extra+d and r.valid[prev]==index-1-d
                                      and np.array_equal(r.pcm[prev,d],self.readback[j]))
        # Publish the actual block first. Preparing the emergency continuation
        # must not hold up the callback for the normal case.
        self.ready[j]=index
        if r is not None:r.remember(self,index)

    def run(self):
        try:
            while True:
                i=self.jobs.get()
                if i is None:return
                if isinstance(i,Event):
                    i.set()
                    continue
                tic=time.perf_counter()
                x=self.pending_in[i%CAPACITY]
                if self.convert_in:x=self.convert_in(x)
                self.peak=max(self.peak,float(abs(x).max()))
                self.duet.step(x)
                self._put(i+1+self.extra,self.duet.pending)
                log=self.duet.decoder.log
                self.total+=len(log)
                log.clear()
                self.completed=i+1
                now=time.perf_counter()
                ms=1000.*(now-tic)
                self.cpu_max=max(self.cpu_max,ms)
                self.cpu_over+=int(ms>=1000/HZ)
                if self.measure:self.events.append((i,tic,now))
        except BaseException as exc:
            self.error=exc

    def __enter__(self):
        if self.worker is not None:raise RuntimeError('already started')
        self.worker=Thread(target=self.run,daemon=True,name='Fuyin-06')
        self.worker.start()
        return self

    def wait(self,timeout=5.):
        """Drain during tests or shutdown only. Never called by the driver."""
        if self.error:raise RuntimeError('演奏计算中断') from self.error
        if not self.worker or not self.worker.is_alive():raise RuntimeError('未启动计算线程')
        done=Event()
        self.jobs.put(done)
        if not done.wait(timeout):
            if self.error:raise RuntimeError('演奏计算中断') from self.error
            raise TimeoutError('计算等待超时')

    def __exit__(self,kind,exc,tb):
        self.jobs.put(None)
        self.worker.join(5.)
        if self.worker.is_alive():raise TimeoutError('计算线程未能结束')
        # Audio buffers contain only recent PCM, and never go to disk.
        self.pending_in.fill(0.)
        self.readback.fill(0.)
        if self.ringout is not None:self.ringout.wipe()
        if exc is None and self.error:raise RuntimeError('演奏计算中断') from self.error

    def callback(self,indata,outdata,frames,when,status):
        begin=time.perf_counter()
        if status:self.errors+=1
        i=self.count
        if self.error is not None or frames!=self.frames or i-self.completed>=CAPACITY-1:
            outdata.fill(0.)
            if self.error is None:self.error=RuntimeError('输入块尺寸不符或实时处理长时间落后')
            raise RuntimeError('实时演奏中断') from self.error
        j=i%CAPACITY
        prev=(i-1)%CAPACITY
        r=self.ringout
        if i<self.extra:
            outdata.fill(0.)
        elif self.ready[j]==i:
            outdata[:]=self.readback[j,:,None]
            if self.recover:
                k=len(self.attack)
                if self.bridge is None:
                    outdata[:k]*=self.attack[:,None]
                elif not r.identical[self.bridge][self.depth-1]:
                    outdata[:k]*=self.attack[:,None]
                    outdata[:k]+=(r.pcm[self.bridge,self.depth,:k]*self.release)[:,None]
                self.recover=False
                self.bridge=None
                self.depth=0
            self.sample=float(outdata[-1,0])
        else:
            # The missing target is discarded by absolute index. Never insert
            # an arbitrary block of delay or postpone the rest of the song.
            if not self.recover and r is not None and i>self.extra and r.valid[prev]==i-1:
                self.bridge=prev
                self.depth=0
            if self.bridge is not None and self.depth<2:
                outdata[:]=r.pcm[self.bridge,self.depth,:,None]
                self.depth+=1
                self.bridged+=1
                self.sample=float(outdata[-1,0])
            elif self.bridge is not None:
                np.multiply(r.pcm[self.bridge,2,:,None],r.end[:,None],out=outdata)
                self.faded+=1
                self.sample=0.
                self.bridge=None
            else:
                k=len(self.release)
                outdata[k:]=0.
                np.multiply(self.release[:,None],self.sample,out=outdata[:k])
                self.sample=0.
                self.bridge=None
            self.recover=True
            self.starved+=1
            if self.measure:self.drops.append(i)
        self.pending_in[j]=indata[:,self.channel]
        self.jobs.put(i)
        self.count=i+1
        dt=time.perf_counter()-begin
        self.longest_ms=max(1000.*dt,self.longest_ms)
        self.deadlines+=int(dt>=1/HZ)

    def summary(self):
        return (f'已处理 {self.count/HZ:.1f} 秒，AI 演奏 {self.total} 次。'
                f'播放缓冲额外 {self.extra*40} ms，回调最慢 {self.longest_ms:.2f} ms，'
                f'回调超时 {self.deadlines} 次，未就绪 {self.starved} 块，原弦续响 {self.bridged} 块，驱动提示 {self.errors} 次。'
                f'演奏计算最慢 {self.cpu_max:.1f} ms，输入峰值 {20*np.log10(max(1e-6,self.peak)):.1f} dBFS。')
