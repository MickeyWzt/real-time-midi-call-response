"""A musical clock inferred from the statistics of played solo guitar.

The runtime samples grid activity rather than retrieving or looping bars.
It then generates correlated variations in arrival, release and accent.
"""
from __future__ import annotations
from collections import deque
from functools import lru_cache
from math import cos, log, pi
from scipy.special import expit
import numpy as np
from fy.paths import MODELS

CLOCK=MODELS/'phrasing06.npz'

def beat_context(t,history,period):
    g=t-history[-1] if history else 16
    prev=history[-1]-history[-2] if len(history)>1 else 4
    phase=t%4
    bar=t%16
    m=sum(t-k<=16 for k in history)
    f=sum(t-k<=4 for k in history)
    return np.asarray([phase==0,phase==1,phase==2,phase==3,bar==0,bar==8,bar>11,
                      g==1,g==2,g==3,g==4,g>4,g>6,prev==1,prev==2,prev>=4,
                      g==prev,phase==0 and g>1,phase==2 and g>1,period,
                      period*(g==1),period*(phase%2),min(g,8),m,f,
                      (t-16) in history,(t-8) in history,(t-4) in history,(t-2) in history,
                      g==1 and prev==1,g==1 and prev>=3,
                      m*(g==1),m*(phase%2),m*(phase==0),f*(g==1),
                      .5*min(g,4)*(prev>=3),min(prev,6)*(g>3)],float)

def line_context(slot,duration,step,prev,register):
    return np.array([slot%4==0,slot%4==2,slot==0,slot>=12,slot%2,
                     min(duration,1.),duration<.192,duration>.34,
                     step==0,min(abs(step),8),min(abs(prev),8),step*prev>0,
                     step*prev<0,register/12,(register/12)**2,step/6,step*register/30],float)

def touch_context(slot,gap,span,period,step):
    return np.array([slot%4==0,slot%4==2,slot%2==1,slot==0,slot==8,slot>11,
                     min(gap,.81),min(span,.81),gap<.184,span<.184,gap>period,
                     span>period,period,min(gap/period,2.),min(span/period,2.),
                     abs(step)<3,min(abs(step),8),step==0,step>0],float)

def gap_context(slot,span,beat,top,lower,prior):
    """A planned upper voice and available time, never the performed fill."""
    r=span/beat
    return np.array([slot==0,slot%4==0,slot%4==2,slot%2,slot>=12,
                     span,np.log(max(.1,span)),r,abs(r-1),abs(r-2),np.cos(np.pi*r),
                     beat,(top-60)*.10,lower,prior,lower*span,prior*span,lower*(slot==0)],float)

class Groove:
    def __init__(self):
        with np.load(CLOCK,allow_pickle=False) as f:
            self.w=dict(f)

    def predict(self,label,x):
        w=self.w
        return np.clip((x-w[label+'m'])/w[label+'s'],-4,4)@w[label+'w']+w[label+'b']

    def cycle(self,bar,part,history,grid,rng):
        """Sixteenth-note hazards under a sparse phrase-level arc."""
        pos=bar%8
        resting=pos in (3,7)
        bias=(-.32,-.15,.10,-.51)[part]+(.12 if pos in (1,5) else .0)
        start=bar*16
        result=[0]
        hist=deque(list(history)+[start],maxlen=18)
        for k in range(1,16):
            if k>=(10 if pos==7 else 12 if resting else 16):break
            if len(result)>=(7,8,9,6)[part]:break
            gap=k-result[-1]
            if grid*.25*gap<.107:continue
            if len(result)>=3 and result[-1]-result[-3]<=2 and gap==1:continue
            if k==15 and (resting or result[-1]>12):continue
            x=beat_context(start+k,hist,grid)
            z=self.predict('onset',x)+bias
            if len(result)>=6:z-=.58
            if k-result[-1]>=6:z+=1.22
            if gap==1 and grid<.52:z-=.42
            if k in (8,12) and resting:z+=.37
            if rng.random()<expit(z):
                result.append(k)
                hist.append(start+k)
        if len(result)<3:
            result=sorted(set(result+[4,8]))
        return tuple(result)

    def touch(self,slot,gap,span,beat,step,rng):
        design=touch_context(slot,gap,span,beat,step)
        avg=self.predict('touch',design)
        variation=self.w['cholesky']@np.clip(rng.normal(size=3),-1.9,1.9)
        return avg+variation*np.array([.59,.76,.45])

@lru_cache(maxsize=1)
def groove():
    return Groove()
