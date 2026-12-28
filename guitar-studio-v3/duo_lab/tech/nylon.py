"""Continuous finger dynamics for the Meta nylon bank.
Channels 0/1/2 are Finger/Pick/Pick. Do not change tools on accents.
"""
from __future__ import annotations
from functools import lru_cache
import math
import numpy as np
from scipy import fft,signal
from fy.instrument import get_bank, OPEN, SR
from .voicing import round_tip

def frequency(p):
    return 440.*2**((p-69)/12.)

def power(y):
    return float(np.sqrt(np.mean(y*y)+1.e-12))

class Nylon:
    """Cache only real finger plucks. Separate a pluck's body thud from tone."""
    def __init__(self):
        library=get_bank('nylon')
        from fy.paths import MODELS
        with np.load(MODELS/'intonation06.npz',allow_pickle=False) as cfg:
            tuning=cfg['cents']
        notes=[k for k,v in library.info.items() if k[2]==0 and 'Finger' in v['source']]
        self.map={}
        prepared={}
        for s,base in enumerate(OPEN):
            for p in range(base,base+21):
                key=min(notes,key=lambda k:10*abs(k[1]-p)+4*abs(k[0]-s))
                if key not in prepared:
                    x,rate,center,_,_=library.sample(*key)
                    fret=key[1]-OPEN[key[0]]
                    if 0<=fret<=20:center=key[1]+float(tuning[key[0],fret])*.01
                    if rate!=SR:raise ValueError('nylon format')
                    f=frequency(key[1])
                    # Reduce sub-fundamental body knock when several fingers
                    # play at once. Leave the note's actual decay untouched.
                    cut=min(390.,f*(.69 if key[1]>53 else .51))
                    sos=signal.butter(3,cut,fs=SR,btype='highpass',output='sos')
                    high=signal.sosfilt(sos,x).astype('f')
                    low=.12 if key[1]>53 else .38
                    clean=np.ascontiguousarray(high+low*(x-high))
                    clean=round_tip(clean,key[1])
                    # Measured RMS is computed after the high pass. Do not
                    # equalize note by note across the release.
                    r=power(clean[:int(rate*.21)])
                    gain=.088/(max(.042,r)**.86*.26**.14)
                    clean.flags.writeable=False
                    prepared[key]=(clean,rate,center,gain,None)
                self.map[s,p]=prepared[key]
        self.keys=sorted(prepared)
        self.colours={}
        for k,(x,rate,center,gain,_) in prepared.items():
            edge=x[:round(.045*rate)]
            # Tilt is relative to the rest of the attack. The nearest
            # recording must be another finger pluck on the very same wire.
            bright=20*math.log10(power(np.diff(edge))/power(edge))
            attack=20*math.log10(power(edge)*gain)
            self.colours[k[:2]]=bright,attack

    def alternate(self,n,last,tint):
        s,p=n.string,n.pitch
        if (s,p) not in self.colours:return 0
        c,a=self.colours[s,p]
        choices=[]
        for step in (0,1,-1,2,-2):
            if p+step==last or (s,p+step) not in self.colours:continue
            b,l=self.colours[s,p+step]
            if abs(l-a)>3.7 or abs(b-c)>5.7:continue
            choices.append((abs(tint-(b-c))+.52*abs(l-a)+.64*abs(step),step))
        return min(choices)[1] if choices else 0

    def source(self,n,rr):
        x,sr,center,gain,r=self.map[n.string,n.pitch+getattr(n,'take',0)]
        # Unlike a random pitch wobble the offset is fixed throughout the
        # pluck and bounded by a few cents. Less on an unloaded open string.
        pressure=.009 if n.pitch==OPEN[n.string] else .023
        shift=pressure*(.42*math.sin(n.pitch*3.17+rr*2.329)+.75*(n.velocity-.48))
        return x,sr,center-shift,gain,r

@lru_cache(maxsize=1)
def nylon():
    return Nylon()

def colour(x,n,rr):
    """Shape the fingernail band continuously without retriggering a pick."""
    strength=n.velocity
    tip=.62*(strength-.46)+.074*math.sin(2.39*rr+.743*n.pitch)+.092*getattr(n,'tint',0.)
    if n.kind in ('hammer','pull','slide'):tip-=.19
    if n.kind in ('up','down','fan','snap'):tip+=.22
    # Smooth 5-sample shelf with zero relative delay.
    if abs(tip)>.002:
        x[2:-2]+=(x[2:-2]-.25*(x[:-4]+x[4:]+x[1:-3]+x[3:-1]))*tip
    return x

class Chamber:
    """Causal short room. Quiet early reflections, then a diffuse tail.
    Partitioned convolution, dry path has no added buffering.
    """
    def __init__(self,block=1920,wet=.121):
        self.n=block
        rng=np.random.default_rng(6314)
        length=9*block
        t=np.arange(length)/SR
        z=signal.sosfilt(signal.butter(2,(132,5400),btype='bandpass',fs=SR,output='sos'),
                         rng.standard_normal(length))
        z*=np.minimum(1.,np.maximum(0.,(t-.019)*102))*np.exp(-t*16.0)
        z*=.63/np.linalg.norm(z)
        z[[427,623,806,934,1168,1380,1651]]+=[.49,.41,-.38,.235,.14,-.17,.116]
        self.ir=fft.rfft(z.reshape(-1,block).astype('f')*wet,n=2*block,axis=1)
        self.history=np.zeros_like(self.ir)
        self.last=np.zeros(block,'f')

    def step(self,x):
        if x.shape!=(self.n,):raise ValueError('room block')
        self.history[1:]=self.history[:-1]
        self.history[0]=fft.rfft(x,n=2*self.n)
        wet=fft.irfft((self.history*self.ir).sum(0))
        y=x+wet[:self.n]+self.last
        self.last[:]=wet[self.n:]
        return y

def room_pass(x,wet=.121):
    n=1920
    space=Chamber(n,wet=wet)
    z=np.pad(x,(0,(-len(x))%n)).reshape(-1,n)
    return np.concatenate([space.step(part) for part in z])[:len(x)]
