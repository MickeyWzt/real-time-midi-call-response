"""Estimate one stable playing and capture profile from an opening phrase.

No microphone signal is fed to the renderer. The low-dimensional controls
are frozen until the player explicitly changes references.
"""
from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit
from . import portrait as m,resident as r
from .instrument import ROOT,SR
from .features import change_rate,mono

MODEL='channel_1'
B=m.BANDS
HZ=m.CENTERS
I=np.eye(B)
D=np.diff(I,axis=0)
E=np.diff(D,axis=0)
SMOOTH=np.linalg.inv(I+.115*D.T@D+.58*E.T@E).astype('f')
T=SR/m.HOP

def describe(obs,events):
    if obs is None:return None
    power,hands,expected,n=obs
    log=m.db(power);real=m.db(hands)
    normal=m.db(expected)
    delta=log-m.db(expected[0]*.34+expected[1]*.66)
    if not len(events):return None
    pitch=np.array([p for g in events for s,p in g.strings])
    size=np.array([len(g.strings) for g in events])
    lengths=np.array([g.duration for g in events])
    gains=np.array([g.gain for g in events])
    presence=np.r_[np.percentile(pitch,[12,50,88]),size.mean(),np.mean(size>=2),
        lengths.mean(),np.median(lengths),gains.std(),gains.mean(),np.mean(gains>=1.21),
        np.log(1+n),np.log(1+len(gains)),np.mean([g.articulation=='finger' for g in events])]
    return np.r_[log,real.ravel(),delta,(real-normal).ravel(),
                 real[0]-real[1],normal.ravel(),presence].astype('f')

@lru_cache(3)
def weights(name):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def predict(x,model=MODEL):
    z=weights(model) if isinstance(model,str) else model
    h=np.clip((x-z['avg'])/z['sd'],-4.,4.)
    for j in range(3):
        h=h@z['w'+str(j)]+z['b'+str(j)]
        if j<2:h*=expit(h)
    return (np.reshape(h,(*x.shape[:-1],4,B))*z['span']+z['bias'])@SMOOTH

def controls(y,confidence=1.,sr=SR):
    # One transfer function for the entire session and two continuous
    # physical gradients. No note-wise refitting or peak correction.
    mask=np.clip((.495*sr-HZ)/(.097*sr),0.,1.)
    bright=np.clip(np.log2(HZ/3200.),0.,1.)
    y=y.copy()*confidence
    y[0]-=np.mean(y[0,2:11])
    common=np.clip(y[0],-9.-bright*14.,8.+bright*1.8)*mask
    # Limit coloration changes. In particular a quiet string must not
    # bring up noise in unused frequency bands.
    remaining=np.maximum(0.,np.minimum(4.8,10.3-common))
    rows=np.clip(y[1:],-remaining,remaining)*mask
    return tuple(tuple(float(v) for v in np.round(curve,3)) for curve in [common,*rows])

def frozen(x,sr,events,model=MODEL):
    use=[g for g in events if g.t<=8.]
    if not use:return ()
    t=max(0.,min(use[0].t-.15,len(x)/sr-1.))
    last=min(t+7.,len(x)/sr)
    e=[replace(g,t=g.t-t) for g in use if t<=g.t<last-.01]
    if not e:return ()
    p=m.spectrum(change_rate(mono(x[round(sr*t):round(sr*last)]),sr,SR))
    a=m.observe(p,e)
    u=describe(a,e)
    if u is None:return ()
    certainty=float(np.sqrt(min(1.,.42+len(e)*.102,.22+a[-1]/154)))
    return controls(predict(u,model),certainty,sr)

def infer(x,sr,events,model=MODEL):
    f=frozen(x,sr,events,model)
    return replace(r.HOUSE,response=f[0],gradients=f[1:]) if f else r.HOUSE
