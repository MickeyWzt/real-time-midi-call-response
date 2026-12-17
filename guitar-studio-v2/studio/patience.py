"""Causal prediction of the next inter-onset interval.

No look-ahead, no inferred phase from later notes, no duration of the last
note. These quantiles describe pauses in playing, not a human's willingness
to give up a turn. Only the handoff policy can decide when to play.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.special import expit
from .instrument import ROOT

HISTORY=12
TAUS=(.50,.75,.875,.925,.96,.98)

def encode(times,top,counts,amps,durations,*,window=HISTORY,only_last=False):
    """Features for every prefix, or just the available online prefix."""
    t=np.asarray(times,'d')
    n=len(t)
    p=np.asarray(top,float)
    c=np.asarray(counts,float)
    a=np.asarray(amps,float)
    d=np.asarray(durations,float)
    j=np.arange(n)[-1:] if only_last else np.arange(n)
    sizes=np.broadcast_to(np.asarray(window,int),j.shape)
    index=j[:,None]-np.arange(HISTORY)[None,:]
    past=(j[:,None]-index)<sizes[:,None]
    valid=(index>=0)&past
    k=np.maximum(0,index)
    i=np.maximum(0,index-1)
    good=valid&(k>0)&((j[:,None]-index+1)<sizes[:,None])
    delta=np.clip(t[k]-t[i],.032,4.)
    log=np.log(delta/.35)
    denom=np.maximum(1,good.sum(1))
    mean=(log*good).sum(1)/denom
    std=np.sqrt(np.maximum(0.,(log*log*good).sum(1)/denom-mean**2))
    levels=np.log(np.clip(a[k],.01,10.))
    relative=levels-(levels*valid).sum(1,keepdims=True)/valid.sum(1,keepdims=True)
    # Present only measurements complete by the current onset.
    width=np.clip(c[k],1,6)/5
    step=np.clip((p[k]-p[i])/10,-1.4,1.4)
    gate=np.clip(d[i]/delta,.05,1.0)
    data=np.stack([good*log,good*(log-mean[:,None]),good*step,good*(step==0),
              width*valid,relative*valid,gate*good,valid.astype(float),good.astype(float)],2)
    summaries=[mean,std,np.max(np.where(good,log,-2.5),1),np.min(np.where(good,log,2.5),1)]
    for period in (1,2,3,4,6):
        mask=good[:,period:]&good[:,:-period]
        measure=np.abs(log[:,period:]-log[:,:-period])
        value=(mask*measure).sum(1)/np.maximum(1,mask.sum(1))
        summaries.extend((np.where(mask.any(1),value,.7),log[:,period-1]*good[:,period-1]))
    return np.concatenate((data.reshape(len(j),-1),np.stack(summaries,1)),axis=1).astype('f')

@lru_cache(1)
def load():
    with np.load(ROOT/'models/breath.npz',allow_pickle=False) as z:return dict(z)

def network(x,w):
    for k in range(3):
        x=x@w['w'+str(k)]+w['b'+str(k)]
        if k<2:x*=expit(x)
    # Positive increments prevent quantile crossing in every exported model.
    return x[:,:1]+np.cumsum(np.pad(np.logaddexp(x[:,1:],0),((0,0),(1,0))),1)

def anticipate(events):
    e=events[-HISTORY:]
    x=encode([g.t for g in e],[max(g.notes) for g in e],[len(g.notes) for g in e],
             [g.gain for g in e],[g.duration for g in e],only_last=True)
    y=network(x,load())[0]
    return tuple(map(float,np.clip(.35*np.exp(y),.05,3.7)))
