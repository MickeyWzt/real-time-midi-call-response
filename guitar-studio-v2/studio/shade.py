"""Relative attack contrast for a played phrase.

Broadband loudness measured only on the strongest sounding frames can
conceal a reply that turns every soft note into a loud one. Match robust
onset percentiles as well. Retain the order, envelope and independently
chosen accents of the new phrase. This is a monitor calibration, not
automatic gain control on a live input.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import signal
from .features import mono
from . import voiced

@dataclass(frozen=True)
class Dynamics:
    count:int=0
    quiet:float=0.
    middle:float=0.
    strong:float=0.
    pace:float=0.
    level:float=0.

@lru_cache(16)
def filters(sr):
    return (signal.butter(2,119.,fs=sr,btype='highpass',output='sos'),
            signal.butter(1,1720.,fs=sr,btype='highpass',output='sos'))

def levels(x,sr,v):
    y=mono(x)
    lo,hi=filters(sr)
    # A simultaneous chord is one attack, however many strings it contains.
    body=signal.sosfilt(lo,y)
    edge=signal.sosfilt(hi,y)
    square=.19*y*y+.84*body*body+2.10*edge*edge
    at=np.clip(np.rint(v[:,0]*sr).astype(int),0,len(y))
    off=np.minimum(at+round(.069*sr),np.r_[at[1:],len(y)])
    a=np.r_[0.,np.cumsum(square,dtype='d')]
    amp=10.*np.log10(1.e-12+(a[off]-a[at])/np.maximum(1,off-at))
    ok=((off-at)>.029*sr)&(v[:,8]>.16)
    ok&=amp>max(-92.,np.max(amp,initial=-92.)-25.5)
    return at,amp,ok

def stamp(x,sr,v,rms):
    if len(v)<5 or rms<.00003:return Dynamics()
    _,a,ok=levels(x,sr,v)
    if ok.sum()<5:return Dynamics()
    db=20.*np.log10(rms)
    high=np.percentile(a[ok],[15,50,85])-db
    pace=float(np.median(np.diff(v[ok,0])))
    return Dynamics(int(ok.sum()),*map(float,high),pace,float(db))

def hear(x,sr,events,rms):
    return stamp(x,sr,voiced.events(events),rms)

def corrections(amp,valid,rms,pace,style):
    db=float(20.*np.log10(max(.00001,rms)))
    quant=np.percentile(amp[valid]-db,[15,50,85])
    source=np.array([style.quiet,style.middle,style.strong])
    group=max(1,min(style.count,int(valid.sum())))
    coverage=min(1.,group/12.)*np.exp(-.73*abs(np.log(max(.08,pace)/max(.08,style.pace))))
    # Keep a completely different phrase, heavily tied chord or isolated
    # loud transient from determining the whole reply's level.
    delta=source-quant
    global_db=float(coverage*np.clip(.60*delta[1]+.30*delta[2]+.1*delta[0],-3.65,1.46))
    edge=np.clip(delta-delta[1],[-4.35,-.0,-1.6],[1.55,.0,2.5])
    # Uncertain differences under a decibel need no phrase reshaping.
    edge=np.sign(edge)*np.maximum(0.,abs(edge)-.66)
    curve=np.interp(amp-db,quant+np.arange(3)*1.e-6,edge)
    curve*=coverage*.81
    curve[~valid]=0.
    return global_db,curve

def apply(x,sr,events,style,rms,amount=1.):
    if style.count<5 or len(events)<5 or rms<.000005:return x,1.
    at,amp,valid=levels(x,sr,events)
    if valid.sum()<5:return x,1.
    pace=float(np.median(np.diff(events[valid,0])))
    master,curve=corrections(amp,valid,rms,pace,style)
    master*=amount;curve*=amount
    if max(abs(curve),default=0.)<.09:return x,10.**(master/20.)
    # Interpolate before the rake, not in the transient. No step at the
    # boundaries. Less change where earlier strings are still vibrating.
    delta=np.diff(at,prepend=at[0]-sr)
    cross=np.clip(.37*delta,1,sr*.084).astype(int)
    start=np.maximum(at-cross,0)
    tab=np.stack([start,at],1).ravel()
    db=np.stack([np.r_[curve[0],curve[:-1]],curve],1).ravel()
    times=np.arange(0,len(x),max(1,sr//1000))
    gain=np.power(10.,np.interp(times,tab,db)/20.)
    gain=np.interp(np.arange(len(x)),times,gain).astype('f')
    y=x*gain if x.ndim==1 else x*gain[:,None]
    return y,float(10.**(master/20.))

def monitor(x,sr,notes,rms,style):
    if style.count<5 or len(notes)<5 or rms<.000005:return 1.
    v=voiced.events(notes)
    _,a,ok=levels(x,sr,v)
    if ok.sum()<5:return 1.
    pace=float(np.median(np.diff(v[ok,0])))
    db,_=corrections(a,ok,rms,pace,style)
    return float(10.**(db/20.))
