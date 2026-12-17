"""Learned force at a measured body mode, only on sufficiently early stops."""
from __future__ import annotations
from . import soundpost as p,voiced
from .features import change_rate
from .instrument import ROOT
from functools import lru_cache
import numpy as np
from scipy.special import expit

MODEL='release_field_1'
CAP=np.asarray([.75,.78,.54],'f')
@lru_cache(2)
def weights(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def predict(x,w=None):
    if w is None:w=weights()
    h=((x-w['mean'])/w['scale']).clip(-3.5,3.5)
    h=h@w['w0']+w['b0']
    return CAP*expit((h*expit(h))@w['w1']+w['b1'])

def render(y,sr,v,field,seed,power=1.,w=None):
    if not field.modes or power<=.0:return y,0
    moves=p.interventions(y,sr,v,field)
    if not moves:return y,0
    gain=predict(p.descriptors(v,field,moves),w)*power
    buses,_=p.force(y,sr,v,field,seed,gain)
    delta=change_rate(buses.sum(0),p.RATE,sr)[:len(y)]
    return y+(delta if y.ndim==1 else delta[:,None]),len(moves)
