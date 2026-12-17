"""Compact nonlinear circuits fit to re-amped guitar hardware at 48 kHz."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import signal,fft
from .instrument import ROOT

MODEL='pedals_1'
NAMES=('TubeScreamer','BluesDriver','RAT')
LOOK=48

@lru_cache(2)
def load(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:return dict(z)

def effect(source,arm,w,linear=False,aligned=True):
    x=np.asarray(source,dtype='f')
    if not len(x):return x
    k=w['linear' if linear else 'direct'][arm]
    y=signal.oaconvolve(x,k)
    if not linear:
        pre,bias,out=w['pre'][arm],w['bias'][arm],w['post'][arm]
        for taps,dc,filters in zip(pre,bias,out):
            in_band=signal.oaconvolve(x,taps)[:len(x)]
            bend=np.tanh(in_band+dc)-np.tanh(dc)
            wet=signal.oaconvolve(bend,filters)
            y[:len(wet)]+=wet
    at=LOOK if aligned else 0
    return y[at:at+len(x)].astype('f',copy=False)
