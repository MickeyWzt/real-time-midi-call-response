"""Wiener-Hammerstein branches exported as finite filters and memoryless curves."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import signal
from .instrument import ROOT

@lru_cache(4)
def load(key='combo'):
    with np.load(ROOT/'models'/(key+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def process(source,w,linear=False):
    x=np.asarray(source,dtype='f')
    linear_filter=w['reference'] if linear else w['direct']
    y=signal.oaconvolve(x,linear_filter)[:len(x)]
    if not linear:
        for kernel,bias,weight in zip(w['pre'],w['bias'],w['post']):
            band=signal.oaconvolve(x,kernel)[:len(x)]
            band=np.tanh(band+bias)-np.tanh(bias)
            y+=signal.oaconvolve(band,weight)[:len(x)]
    return y.astype('f',copy=False)
