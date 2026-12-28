"""Past-only features shared exactly by the trainer and live guitarist."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from math import cos,sin,pi,log
import numpy as np
from scipy.special import expit
from fy.paths import MODELS

CHECKPOINT=MODELS/'placement06.npz'
HEADS=('link','short','brush','motion','glide','up')

@dataclass(frozen=True)
class Moment:
    time:float
    top:int
    beat:float
    phase:float
    partner:int
    lead:bool

@dataclass(frozen=True)
class Sweep:
    time:float
    chord:object
    up:bool=False

def features(q:Moment,history):
    # Goal note, recent rhythm, pitch contour and actual partner history.
    # No target/string annotation, future duration or post-contact audio.
    a=history[-1] if history else q
    b=history[-2] if len(history)>1 else a
    c=history[-3] if len(history)>2 else b
    ioi=q.time-a.time if history else 2.
    g1=a.time-b.time if len(history)>1 else 2.
    g2=b.time-c.time if len(history)>2 else 2.
    d=q.top-a.top
    last=a.top-b.top
    current=abs(d)
    f=q.phase*2*pi
    reg=(q.top-61)/12
    beat=q.beat
    rate=sum(q.time-i.time<1.995 for i in history)
    density=min(q.partner,12)/8.
    repeat=int(d==0)
    return np.asarray([
        q.lead,reg,abs(reg),q.top<54,q.top>=64,q.top in (40,45,50,55,59,64),
        min(9,current),min(4,current),int(current<3),int(current==1),repeat,
        d>0,min(abs(last),7),last*d>0,d*last<0,q.top==b.top,
        min(ioi,1.45),min(1.5,ioi/beat),min(g1,.96),min(g2,.96),
        min(2.,ioi/max(.075,g1)),min(ioi,.41),ioi<.185,ioi>.56,ioi>.86,
        beat,cos(f),sin(f),cos(f*2),sin(f*2),abs(cos(f)),
        cos(f)*q.lead,cos(f)*min(ioi,.68),cos(f*2)*min(ioi,.68),
        min(rate,12)/8.,density,min(len(history),3),density*q.lead,
        min(current,6)*min(ioi,.65),reg*min(ioi,.65),
        min(current,6)*cos(f),int(current<=2)*min(ioi,.55),
        rate*min(ioi,.75),min(rate,10)*density
    ],dtype=float)

def direction(q:Sweep,history):
    seq=list(history)[-18:]+[q]
    gaps=[b.time-a.time for a,b in zip(seq,seq[1:])][::-1]
    t=np.asarray((gaps+[1.64]*7)[:7])
    change=float(not history or history[-1].chord!=q.chord)
    nearest=min(len(gaps),7)
    normal=float(np.median(t[:max(1,nearest)]))
    ratio=t[0]/max(.08,normal)
    rel=t[0]/np.maximum(.08,t[1:4])
    repeat=int(len(gaps)>2 and abs(t[0]-t[1])<.12*t[1])
    # Estimate the smallest subdivision supported by the preceding rhythm.
    # A chord change is a new anchor, independent of our last predicted direction.
    span=np.minimum(2.3,[*gaps] or [1.])
    unit=float(np.quantile(span,.12))
    steps=np.clip(np.rint(span/max(.08,unit)),1.,9.)
    unit=float(np.median(span/steps))
    same=0
    while same<len(seq)-1 and seq[-same-2].chord==q.chord:same+=1
    since=min(16,same)
    ticks=int(steps[:since].sum()) if since else 0
    beat=int(steps[0])
    scale=min(1.,unit)
    idle=min(1.8,q.time-seq[-1-since].time)
    density=np.mean(steps==1.)
    group=np.std(steps)
    return np.r_[change,min(len(history),3),np.minimum(t,.96),
        min(ratio,2.5),np.minimum(rel,3.),np.minimum(rel,1.),
        np.abs(t[:3]-t[1:4])<.059,repeat,min(1.,normal),
        t[0]<.33,t[0]<.19,t[0]>.58,scale,density,group,idle,
        since%2, ticks%2, beat%2, (ticks%2)*(beat%2), (ticks%2)*scale,
        (ticks%2)*density, (ticks%2)*group, (ticks%2)*(since%2),
        (ticks%2)*change, (ticks%2)*min(t[0],.96), (since%2)*density,
        float(ticks%4==0),float(ticks%4==1), float(ticks%4==2),
        float(steps[0]==1.), float(steps[0]==2.), (ticks%2)*(scale<.44),
        float(steps[0]==1.)*change, float(steps[0]==1.)*density]

class Placement:
    def __init__(self,path=CHECKPOINT):
        with np.load(path,allow_pickle=False) as z:
            if z['schema'].item()!=1:raise ValueError('placement format')
            self.params={k:(z[k+'_mu'],z[k+'_scale'],z[k+'_weight'],float(z[k+'_bias']))
                         for k in HEADS}

    def score(self,kind,x):
        mu,scale,w,bias=self.params[kind]
        v=np.clip((x-mu)/scale,-4.,4.)
        return expit(v@w+bias)

    def probabilities(self,current,history):
        x=features(current,history)
        return {kind:float(self.score(kind,x)) for kind in HEADS[:-1]}

@lru_cache(maxsize=1)
def policy():
    return Placement()
