"""Causal estimate of the next supporting beat from a partner's attacks.

Fit a clock only to the observed pulses. The network can adjust its
projection and report large uncertainty. Never advance through a rest guard.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit

HISTORY=8
FUTURE=4
ROOT=Path(__file__).resolve().parents[1]

def design(stamps):
    # All times in seconds; nan means no reliable event on this beat.
    x=np.asarray(stamps,float).reshape(-1,HISTORY)
    mask=np.isfinite(x)
    r=np.arange(1-HISTORY,1,dtype=float)
    n=np.maximum(1.,mask.sum(1))
    xm=mask@r/n
    ym=np.sum(np.where(mask,x,0.),1)/n
    centered=(r-xm[:,None])*mask
    pulse=np.sum(centered*np.where(mask,x-ym[:,None],0.),1)/np.maximum(.1,np.sum(centered**2,1))
    origin=ym-xm*pulse
    deviations=np.where(mask,x-(origin[:,None]+pulse[:,None]*r),0.)/.034
    magnitude=np.sqrt(np.sum(deviations**2,1)/n)
    features=np.c_[np.clip(deviations,-3.,3.),mask,magnitude.clip(0.,3.),
                   np.log(np.maximum(.144,pulse)/.44)*1.64]
    base=origin[:,None]+pulse[:,None]*np.arange(1,FUTURE+1)
    return features.astype('f'),base,pulse,magnitude

@lru_cache(1)
def model():
    with np.load(ROOT/'models/pocket.npz',allow_pickle=False) as z:
        return dict(z)

def network(x,w):
    for i in range(3):
        x=x@w['w'+str(i)]+w['b'+str(i)]
        if i<2:x*=expit(x)
    return x[:,:FUTURE],np.logaddexp(x[:,FUTURE:],0.)+.08

def clocks(events,feel):
    if len(events)<5 or feel.reliable<.59 or not (len(events)-1==len(feel.units)):
        return None
    phase=feel.position-np.cumsum(np.r_[0.,np.asarray(feel.units)[::-1]])
    on=np.abs(phase-np.rint(phase))<.09
    if on.sum()<5:return None
    ref=round(phase[on][0])
    window=np.full(HISTORY,np.nan)
    for j in np.flatnonzero(on):
        d=ref-round(phase[j])
        if d>=HISTORY:break
        window[-1-d]=events[-1-j].t
    if np.isfinite(window).sum()<5:return None
    return window

def forecast(window):
    x,base,pulse,width=design(window)
    if not .19<pulse[0]<.99 or width[0]>1.32:return None
    change,err=network(x,model())
    return base[0]+np.clip(change[0]*.036,-.064,.064),err[0]*.036,pulse[0]

def follow(events,feel,planned,earliest):
    window=clocks(events,feel)
    if window is None:return planned
    future=forecast(window)
    if future is None:return planned
    points,uncertainty,period=future
    if abs(period-feel.local)>.109*feel.local:return planned
    ix=int(np.argmin(abs(points-planned)))
    delta=points[ix]-planned
    if uncertainty[ix]>.065 or abs(delta)>.16*period:return planned
    confidence=float(np.clip((.078-uncertainty[ix])/.055,.18,.87))
    return max(earliest,float(planned+np.clip(delta*confidence,-.031,.049)))
