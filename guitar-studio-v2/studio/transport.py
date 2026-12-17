"""Sample clock, cancellable playback and in-memory monitoring.

The PortAudio callback is the sole writer of audio position, playback
cursor and device counters. It never calls a classifier, touches a disk,
takes an application lock, or blocks for generation. An armed reply can
still be vetoed by the input in the very block where it would start.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import queue
import numpy as np

def rms(x):
    return float(np.sqrt(max(0.,float(x@x)/max(len(x),1))))

@dataclass
class Slot:
    samples:np.ndarray
    due:int
    threshold:float
    accompaniment:bool=False
    start:int|None=None
    finish:int|None=None
    cursor:int=0
    cancelled:str=''
    fade:int|None=None
    previous_gain:float=0.
    def cancel(self,reason):
        if not self.cancelled:self.cancelled=reason

class Deck:
    """Shared fields are scalar assignments or single-producer references."""
    def __init__(self,sr,channel=0,gain=.6):
        self.sr=sr
        self.channel=channel
        self.now=0
        self.gain=float(gain)
        self.slot=None
        self.events=queue.Queue(maxsize=350)
        self.xruns=self.dropped=0
        self.closed=False
        self.last_loud=-sr*10
        self.ack=0
        self.fade=max(1,round(.016*sr))
        self.recent=deque(maxlen=60)
        self.drums=None
        self.band_notes=()

    def release_band(self):
        # Called by the worker, never by the sound device.
        now=self.now
        tail=[]
        for at,x in self.band_notes:
            n=now-at
            if 0<=n<len(x):
                y=x[n:n+self.fade].copy()
                y*=np.linspace(1.,0.,len(y),dtype='f')
                tail.append((now,y))
        self.band_notes=tuple(tail)

    def bind(self,slot):
        if self.slot is not None:raise RuntimeError('上一轮仍在演奏。')
        self.slot=slot

    def callback(self,indata,outdata,frames,clock=None,flags=None):
        outdata.fill(0)
        if self.closed:return
        start=self.now
        self.now+=frames
        if flags:self.xruns+=1
        mic=indata[:,self.channel].copy()
        level=rms(mic)
        self.recent.append((start,level))
        slot=self.slot
        if slot is not None and slot.finish is None:
            if slot.start is None and not slot.accompaniment:
                if level>slot.threshold:
                    slot.cancel('renewed')
                elif start-self.ack>max(3*frames,.060*self.sr):
                    # If the worker is starved, never play stale material.
                    slot.cancel('backlog')
                elif self.now>slot.due:
                    # A soft pick often touches the string several milliseconds
                    # before the fundamental crosses the normal playing gate.
                    # In a genuinely quiet room, use that relative rise as a
                    # last veto. Never turn it into a note by itself.
                    prior=[v for t,v in self.recent if start-.12*self.sr<t<start-.018*self.sr]
                    if len(prior)>=2:
                        quiet=sum(prior)/len(prior)
                        if level>max(.00068,quiet*4.7) and quiet<.35*slot.threshold:
                            slot.cancel('contact')
                    # Catch notes begun just before this slot was armed,
                    # including those split across host buffer boundaries.
                    for at,power in reversed(self.recent):
                        if at<start-.030*self.sr:break
                        if power>slot.threshold:
                            slot.cancel('renewed')
                            break
            if slot.cancelled and slot.start is None:
                slot.finish=start
            elif self.now>slot.due:
                offset=max(0,slot.due-start) if slot.start is None else 0
                if slot.start is None:
                    slot.start=start+offset
                    slot.previous_gain=self.gain
                samples=slot.samples
                remaining=len(samples)-slot.cursor
                if slot.cancelled and slot.fade is None:slot.fade=slot.cursor
                if slot.fade is not None:remaining=min(remaining,slot.fade+self.fade-slot.cursor)
                n=min(frames-offset,remaining)
                if n>0:
                    part=samples[slot.cursor:slot.cursor+n]
                    gain=self.gain
                    if slot.previous_gain!=gain:
                        part=part*np.linspace(slot.previous_gain,gain,n,dtype='f')
                    else:part=part*gain
                    slot.previous_gain=gain
                    if slot.fade is not None:
                        phase=(slot.cursor-slot.fade+np.arange(1,n+1,dtype='f'))/self.fade
                        part=part*np.maximum(0.,1.-phase)
                    outdata[offset:offset+n]=part[:,None]
                    slot.cursor+=n
                    if n==remaining:slot.finish=start+offset+n
                elif remaining<=0:slot.finish=start+offset
        if self.drums is not None or self.band_notes:
            if self.drums is not None:self.drums.mix(start,outdata)
            for at,y in self.band_notes:
                a=max(at,start)
                b=min(at+len(y),self.now)
                if b>a:outdata[a-start:b-start]+=y[a-at:b-at,None]*self.gain
            np.clip(outdata,-.99,.99,out=outdata)
        try:self.events.put_nowait((start,mic,outdata[:,0].copy()))
        except queue.Full:
            self.dropped+=1
            if slot is not None:slot.cancel('overflow')

class Ring:
    def __init__(self,capacity):
        self.size=capacity
        self.data=np.zeros(capacity,'f')
        self.now=0
        self.low=0
    def reset(self,at):
        self.now=self.low=int(at)
    def push(self,x):
        n=len(x)
        if n>self.size:raise ValueError('主机音频分块过大。')
        pos=self.now%self.size
        k=min(n,self.size-pos)
        self.data[pos:pos+k]=x[:k]
        if k<n:self.data[:n-k]=x[k:]
        self.now+=n
        self.low=max(self.low,self.now-self.size)
    def read(self,start,end):
        start=max(int(start),self.low);end=min(int(end),self.now)
        if end<=start:return np.empty(0,'f')
        pos=start%self.size;k=end-start
        if pos+k<=self.size:return self.data[pos:pos+k].copy()
        return np.r_[self.data[pos:],self.data[:pos+k-self.size]]

class SessionTape:
    """Optional bounded stereo capture in RAM. L is instrument and R is the
    exact application output (including the user's gain, vetoes and fades).
    Only an explicit export writes anything; a second session starts fresh.
    """
    def __init__(self,sr,seconds=600):
        self.sr=sr
        self.blocks=deque(maxlen=seconds)
        self.limit=seconds*sr
        self.partial=np.zeros((sr,2),'int16')
        self.used=0
        self.written=0
        self.truncated=False
    def push(self,mic,answer):
        n=len(mic);pos=0
        while pos<n:
            count=min(self.sr-self.used,n-pos)
            pair=self.partial[self.used:self.used+count]
            pair[:,0]=np.clip(mic[pos:pos+count],-1.,1.)*32767
            pair[:,1]=np.clip(answer[pos:pos+count],-1.,1.)*32767
            self.used+=count;pos+=count;self.written+=count
            if self.used==self.sr:
                self.blocks.append(self.partial)
                self.partial=np.empty_like(self.partial)
                self.used=0
        self.truncated=self.written>self.limit
    @property
    def duration(self):
        return min(self.limit,self.written)/self.sr
    def chunks(self):
        # Export on stop. Immutable completed blocks are never copied here.
        for index,block in enumerate(self.blocks):
            if index==0 and self.truncated and self.used:yield block[self.used:]
            else:yield block
        if self.used:yield self.partial[:self.used]
