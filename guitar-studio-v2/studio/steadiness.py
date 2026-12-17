"""Diagnostics for a regular subdivision without snapping stroke phases.

Recover the rate only. Leave the onsets, lead/lag between the two
directions and the distribution of held versus damped strokes in seconds.
"""
from __future__ import annotations
from functools import lru_cache
from scipy.special import softmax
import numpy as np

def lattice(t,period,beat):
    # Compare several integer subdivisions. Do not accept a dense lattice
    # if it does not explain significantly more of the heard contacts.
    span=t[-1]-t[0]
    if span<2.15 or period<.5 or len(t)<6:return None
    mult=round(2*period/beat)/2
    if mult<1. or abs(period/(mult*beat)-1.)>.036:return None
    div=np.array([1,2,3,4,6])
    counts=mult*div
    ks=(period/counts>=.113)&(period/counts<=1.02)&(counts==counts.astype(int))
    if not ks.any():return None
    counts=counts[ks]
    times=t-t.mean()
    initial=(.68*period+.32*mult*beat)/counts
    def index(intervals):
        angle=times[None,:]/intervals[:,None]
        angle=np.exp(2j*np.pi*angle).mean(axis=1)
        phase=np.angle(angle)/(2*np.pi)
        ticks=np.rint(times[None,:]/intervals[:,None]-phase[:,None])
        ticks=ticks-ticks.mean(1,keepdims=True)
        return np.abs(angle),ticks
    strength,steps=index(initial)
    rank=strength+.051*np.log(initial)
    k=np.argmax(rank)
    v=steps[k]
    if np.ptp(v)<4 or strength[k]<.46:return None
    if len(np.unique(v))<.81*len(t):return None
    scale=initial[k]
    for _ in range(3):
        residual=times-scale*v
        sigma=max(.011,np.median(abs(residual-np.median(residual)))*1.5)
        weight=np.minimum(1.,1.66*sigma/abs(residual-np.median(residual)).clip(.0001))
        center=v@weight/weight.sum()
        scale=((v-center)*weight)@times/(((v-center)*weight)@v)
    if not .964<scale/initial[k]<1.036:return None
    forecast=float(scale*counts[k])
    confidence=float(abs(np.exp((2j*np.pi/scale)*times).mean()))
    # The mean rate can lag a human who has come back to the pulse
    # after pushing or dragging a few strokes. Also estimate rates from
    # the two overlapping halves, using a robust common clock spacing.
    ratios=[]
    for sel in (times<=.125*span,times>=-.125*span):
        if sel.sum()<3 or np.ptp(v[sel])<3:
            ratios.append(1.)
            continue
        x=v[sel];z=times[sel]
        pairs=x[:,None]-x
        i,j=np.where(pairs>.42*np.ptp(x))
        ratios.append(float(np.median((z[i]-z[j])/pairs[i,j])/scale))
    onsets=times-scale*v
    residual=(np.median(onsets[-3:])-np.median(onsets[:3]))/span
    return mult,forecast,confidence,float(sigma),float(scale),*ratios,float(residual)

def candidates(points,feel,period,observed,confidence,support,lock):
    t=np.array([p.t for p in points],float)
    beat=.42*feel.beat+.58*feel.local
    fit=lattice(t,period,beat)
    if fit is None:return None
    mult,slope,regular,spread,spacing,early,late,shift=fit
    pulse=beat*mult
    center=.30*period+.25*slope+.31*pulse+.14*observed
    # Joint evidence from the pulse tracker and the repeated pick actions
    # is partially correlated; a wide posterior is preferable to drift.
    rate=60.*mult/center
    typical=float(60.*mult/(max(1,round(rate/5.))*5.))
    rounded=float(60.*mult/max(1,round(rate)))
    broad=(.58*period+.42*center)
    recent=slope*(.61+.39*late)
    end_to_end=slope*(1.+1.25*shift)
    trend=.6*recent+.4*end_to_end
    possibilities=np.array([period,center,typical,rounded,pulse,slope,broad,recent,end_to_end,trend])
    offset=(possibilities/period-1.)*100.
    motion=(feel.local/feel.beat-1.)*100.
    dev=np.array([period,slope,pulse,observed])/center-1.
    uncertainty=np.std(dev)*100.
    horizon=(t[-1]-t[0])/period
    features=np.array([confidence,support,len(t)/17.,regular,spacing,spread*20.,
                     feel.reliable,abs(motion),motion,uncertainty,horizon/3.,min(1.,mult/8.),
                     float(mult==int(mult)),float(lock is not None),float(lock and lock.override or False),
                     float(round(rate/5.)%2==0),abs(offset[2]),abs(offset[3]),*offset,*abs(offset[4:]),
                     (early-1.)*100.,(late-1.)*100.,(late-early)*100.,shift*100.,
                     100.*(typical-recent)/center,100.*abs(typical-recent)/center,
                     100.*abs(typical-end_to_end)/center,100.*abs(slope-end_to_end)/center,
                     regular*spread/spacing])
    return possibilities,features

MODEL='steadiness_2'

@lru_cache(1)
def weights(name=MODEL):
    from .instrument import ROOT
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def predict(x,periods,w):
    z=np.clip((x-w['mean'])/w['std'],-4.,4.)
    for i in range(3):
        z=z@w[f'w{i}'].T+w[f'b{i}']
        if i<2:z=np.tanh(z)
    delta=(periods/periods[...,:1]-1.)*100.
    prob=softmax(z*.99-np.minimum(36.,.57*delta**2)-40.*(abs(delta)>1.9),axis=-1)
    return np.sum(prob*periods,axis=-1)

def choose(points,feel,period,observed,confidence,support,lock):
    if abs(feel.motion)>.03:return period
    fit=candidates(points,feel,period,observed,confidence,support,lock)
    if fit is None:return period
    rates,x=fit
    result=float(predict(x,rates,weights()))
    return float(np.clip(result,.986*period,1.014*period))
