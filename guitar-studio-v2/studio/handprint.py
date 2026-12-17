"""Predict the distribution of later guitar strokes from a preceding passage."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit
from . import accent
from .features import spectrum,mono

MODEL='handprint_1'
Q=(.2,.5,.8)
STATS=('span','duration','pressure','width','low','fraction','rest','spacing')

def features(grid,times,raw):
    tt=np.asarray(times)
    if len(tt)<5 or len(grid)<8:return None
    where=np.rint(tt*100.).astype(int).clip(0,len(grid)-1)
    bands=grid.reshape(len(grid),2,-1)[:,0]
    volume=np.linalg.norm(bands,axis=1).clip(1.e-6)
    power=accent.measure(volume,where)
    y=accent.relative(accent.observation(raw,power))
    freq=np.cumsum(bands**2,axis=1)/volume[:,None]**2
    # The eight envelopes deliberately average over individual pitches.
    colour=np.column_stack([freq[:,c] for c in (11,19,27,35,43,51,59,67,75)])
    at=np.arange(-3,39)
    z=(where[:,None]+at[None]).clip(0,len(grid)-1)
    trend=np.log(volume[z]/power[:,None]).clip(-4.3,1.37)
    onset=trend[:,:12].reshape(-1,4,3).mean(2)
    hold=trend[:,12:].reshape(-1,5,6).mean(2)
    local=colour[z[:,3:10]].mean(1)
    separation=abs(colour[z[:,13:30]].mean(1)-local)
    v=raw[:,:6];s=raw[:,6:12];g=raw[:,12:18]
    masked=v*np.minimum(1.,.25+s)
    gate=(v*g).sum(1)
    width=np.maximum(1.,s.sum(1))
    difference=np.sqrt(np.sum(v*(g-gate[:,None])**2,1).clip(0.))
    balance=np.sqrt(np.maximum(.0,(s*v*v).sum(1)/width))
    strength=np.c_[width*.25,gate,difference,balance,abs(raw[:,18]-.5),
               (v[:,:2].sum(-1)),masked.max(1),s.max(1),v.max(1)]
    gap=np.diff(tt,append=tt[-1]+np.median(np.diff(tt))).clip(.066,1.1)
    sample=np.column_stack([y,np.log(gap/.32),onset,hold,local,separation,strength])
    pool=np.r_[sample.mean(0),sample.std(0),np.percentile(gap,[16,51,84])]
    return pool.astype('f')

@lru_cache(2)
def model(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz')) as f:return dict(f)

def predict(x,w=None):
    if w is None:w=model()
    h=((x-w['avg'])/w['sd']).clip(-3.,3.)
    for i in range(2):
        q=h@w[f'w{i}']+w[f'b{i}']
        h=q*expit(q) if i==0 else q
    return h*w['norm']+w['center']
