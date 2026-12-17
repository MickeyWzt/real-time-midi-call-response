"""Streaming onset cues, activity floor and optional speaker leakage guard."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import numpy as np
from scipy import signal,fft
from .transport import Ring,rms

@dataclass(frozen=True)
class Frame:
    at:int
    level:float
    gate:float
    active:bool
    strike:bool
    leaked:bool
    flux:float
    rise:float
    tail:float

class Leakage:
    """Look for a delayed copy of recently emitted audio.

    The reference is the exact mix sent to the DAC. Coherence is a veto
    against self-triggering, not a substitute for a hardware loopback or
    acoustic echo canceller. A direct input bypasses this path.
    """
    def __init__(self,sr,enabled):
        self.enabled=enabled
        self.sr=sr
        self.step=6
        self.hop=sr//100
        self.history=Ring(sr//2)
        self.input=Ring(sr//10)
        self.last=-sr
        self.matches=0
        self.delay=None
        self.ratio=0.
        self.last_match=-sr
    def reset(self):
        self.__init__(self.sr,self.enabled)
    def measure(self,y,x,at,minimum):
        if not self.enabled:return False
        self.history.push(x)
        self.input.push(y)
        if np.max(abs(x),initial=0.)>minimum*.34:self.last=at
        if at-self.last>self.sr*.39 or rms(y)<minimum*.67:return False
        width=5*self.hop
        current=self.input.now
        if current<width:return False
        lag=min(self.sr*33//100,current-width)
        m=self.input.read(current-width,current)
        ref=self.history.read(current-width-lag,current)
        # An integer decimator can miss a fractional input latency. Retain
        # the low/mid frequencies and refine in full rate after matching.
        h=self.step
        a=m[:len(m)//h*h].reshape(-1,h).mean(1)
        b=ref[:len(ref)//h*h].reshape(-1,h).mean(1)
        if len(a)>len(b) or rms(a)<minimum*.32:return False
        dots=signal.correlate(b,a,mode='valid',method='fft')
        energy=np.r_[0.,np.cumsum(b*b,dtype='d')]
        norm=energy[len(a):]-energy[:-len(a)]
        score=np.abs(dots)/np.sqrt(np.maximum(.000001,norm*float(a@a)))
        index=int(np.argmax(score))
        delay=lag-index*h
        strength=float(score[index])
        scale=float(dots[index]/max(norm[index],1.e-8))
        aligned=self.delay is not None and abs(self.delay-delay)<.009*self.sr
        previous=at-self.last_match<.22*self.sr
        coherent=strength>.64 or (strength>.46 and aligned and previous)
        if coherent and abs(scale)<4.5:
            v=ref[index*h:index*h+len(m)]
            n=min(len(v),len(m),2*self.hop)
            err=rms(m[-n:]-scale*v[-n:])/max(.0001,rms(m[-n:]))
            if err<.84 or (aligned and strength>.77 and err<.96):
                self.matches+=1
                self.last_match=at;self.delay=delay;self.ratio=abs(scale)
                return True
        return False

class Activity:
    def __init__(self,sr,gate_db=-48.,monitor='headphones'):
        self.sr=sr;self.hop=sr//100
        self.minimum=10.**(gate_db/20.)
        self.leakage=Leakage(sr,monitor=='speakers')
        self.window=np.hanning(self.hop*3).astype('f')
        self.buf=np.zeros(len(self.window),'f')
        self.levels=deque([0.]*10,maxlen=10)
        self.old=None
        self.last=-sr
        self.peak=0.
        self.count=0
        self.noise=.14*self.minimum
        self.noisy=0

    def sample(self,mic,out,at,listening):
        n=self.hop
        leaked=self.leakage.measure(mic,out,at,self.minimum)
        power=rms(mic) if not leaked else 0.
        # Noise adaptation can raise the floor for a persistent background,
        # but never learn a new quiet guitar attack as room noise.
        if listening and power<self.minimum*1.14:
            self.noise=.973*self.noise+.027*power
        gate=max(self.minimum,2.08*self.noise)
        tail=float(np.mean(list(self.levels)[-6:]))
        ref=max(gate*.55,tail)
        rise=power/ref
        self.buf[:-n]=self.buf[n:]
        self.buf[-n:]=0. if leaked else mic
        flux=0.
        if power>=gate*.48 or self.old is not None:
            spec=abs(fft.rfft(self.buf*self.window,2048))[3:279]
            spec=spec.reshape(-1,3).max(1)
            if self.old is not None:
                delta=np.maximum(0.,spec-self.old*1.08)
                flux=float(np.linalg.norm(delta)/max(1.e-6,np.linalg.norm(spec)))
                self.old=self.old*.41+spec*.59
            else:self.old=spec
            if power<gate*.35 and tail<gate*.35:self.old=None
        peak=self.peak
        self.peak=max(power,peak*(.945 if listening else .995))
        self.levels.append(power)
        active=power>=gate
        self.count=self.count+1 if active else 0
        attack=(rise>=1.64 or (flux>.42 and rise>1.13) or (flux>.67 and power>peak*.17))
        # Separate a new onset from an oscillating envelope of one string.
        strike=(not leaked and active and at-self.last>=.059*self.sr and attack and
                (power>max(gate,peak*.059) or tail<gate*.7))
        if strike:self.last=at
        return Frame(at,power,gate,active,strike,leaked,flux,rise,tail)
