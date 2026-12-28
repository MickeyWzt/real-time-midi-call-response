"""Pick a string for a sounding pitch, never a new pitch.

A fret is a decision by the player. The classifier can use its own last
positions, but does not receive any target finger or target-string signal.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from functools import lru_cache
import numpy as np
from fy.instrument import OPEN
from fy.paths import MODELS

FILE=MODELS/'position06.npz'

@dataclass(frozen=True)
class Played:
    time:float
    string:int
    pitch:int

    @property
    def fret(self):
        return self.pitch-OPEN[self.string]

def choices(pitch,lower=()):
    other=[n.pitch-OPEN[n.string] for n in lower if n.pitch>OPEN[n.string]]
    first=max((n.string for n in lower),default=-1)+1
    for s in range(first,6):
        f=pitch-OPEN[s]
        if not 0<=f<=13:continue
        if f and other and max(f,*other)-min(f,*other)>4:continue
        yield s

def evidence(when,pitch,string,past):
    fret=pitch-OPEN[string]
    a=past[-1] if past and when-past[-1].time<1.74 else None
    b=past[-2] if a and len(past)>1 and when-past[-2].time<1.99 else None
    step=pitch-a.pitch if a else 0
    shift=string-a.string if a else 0
    af=a.pitch-OPEN[a.string] if a else 0
    bf=b.pitch-OPEN[b.string] if b else 0
    dist=abs(fret-af) if af and fret else 0
    di=abs(step)
    df=abs(fret-bf) if bf and fret else 0
    dt=min(.95,when-a.time) if a else 1.
    direction=1 if a and b and (a.pitch-b.pitch)*step>0 else 0
    same=int(bool(a and shift==0))
    fast=int(dt<.22)
    quick=max(0.,.58-dt)
    change=int(bool(a and shift))
    repeated=int(step==0 and same)
    w=(pitch-60)/12.
    high=fret>=10
    return [
        # General hand comfort and calibrated register preferences.
        fret==0,fret==1,fret==2,fret==3,fret==4,fret==5,fret==6,fret==7,
        fret==8,fret==9,fret==10,fret==11,fret==12,fret==13,
        string==0,string==1,string==2,string==3,string==4,string==5,
        w*(fret-6)/5,w*w*(fret-6)/5,high*w,string==5 and fret<4,
        # Transitional features and short return paths.
        same,abs(shift),abs(shift)>=2,step*shift<0,dist,dist>4,dist>2,
        same*min(di,6),same*(di<3),same*(di==3),same*(di==4),
        same*(di>=5),change*(di>=5),repeated,
        same*dt,quick*dist,quick*(dist>4),fast*same,fast*dist,
        df,min(df,4),int(bool(b and b.string==string)),
        int(bool(b and b.string==string and b.pitch==pitch)),
        direction*same,step*same/6.,(step>0)*dist,(step<0)*dist,
        (fret==0)*same,high*change,
        (1 if not a else 0)*abs(fret-5)
    ]

class Position:
    def __init__(self,weight,prior,blend):
        self.weight=weight
        self.prior=prior
        self.blend=blend

    def select(self,pitch,when,past,lower=()):
        possible=list(choices(pitch,lower))
        if len(possible)<2:return possible[0] if possible else None
        x=np.asarray([evidence(when,pitch,s,past) for s in possible],float)
        old=self.prior[pitch-40,possible]
        decision=(1.-self.blend)*(x@self.weight)+self.blend*old
        return possible[int(np.argmax(decision))]

    def arrange(self,n,when,past,lower):
        selected=self.select(n.pitch,when,past,lower)
        if selected is None or selected==n.string:return n
        return replace(n,string=selected)

@lru_cache(maxsize=1)
def position():
    with np.load(FILE,allow_pickle=False) as z:
        return Position(z['weight'],z['prior'],z['blend'].item())
