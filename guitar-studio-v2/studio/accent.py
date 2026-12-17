"""Condition a new sweep on the depth and articulation of earlier sweeps.

Roles are relative to a source window. The attacked bass, total struck
width, damping and pressure in a phase are correlated. A joint prediction
can leave a lower string alone on the returning hand. It does not mean
changing the harmony or making that whole gesture quieter.
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import expit,softmax

NAME='accent_1'
# low strings included, early stop, actual contact width, high edge,
# pressure, direction, bass power, attack centre and hand openness.
D=10
STATES=4
def observation(raw,level):
    v=raw[:,:6];a=raw[:,6:12];d=raw[:,12:18]
    weights=v/(v.sum(1,keepdims=True)+1.e-6)
    bass=a[:,:2].max(1)
    high=a[:,4:].max(1)
    top=a[:,5]
    reach=a.sum(1).clip(.0,6.)/5.
    gate=np.sum(weights*d,1)
    db=20.*np.log10(np.asarray(level).clip(1.e-6))
    center=weights@np.arange(6,dtype='f')/5.
    return np.stack((bass,gate,reach,high,db,raw[:,18],weights[:,:2].sum(1),
                    center,top,a[:,2:4].max(1)),1).astype('f')

def measure(level,times):
    return np.asarray([max(1.e-6,np.max(level[max(0,t-1):min(t+9,len(level))]))
                       for t in times],dtype='f')

def relative(obs):
    a=np.array(obs,dtype='f',copy=True)
    mid=np.median(a[:,4])
    a[:,4]=np.clip((a[:,4]-mid)/9.,-1.75,1.4)
    return a

def gather(obs):
    return np.r_[obs.mean(0),obs.std(0)]

def condition(ph,context,previous,upcoming,position):
    """Only hand/tempo and the planned harmonic boundary for future notes."""
    stats=np.stack(ph)
    avg=stats.mean(0)
    return np.r_[avg,stats[-1],stats.std(0),context,
               min(len(ph),3)/3.,np.clip(np.log(max(.061,previous)/.31),-1.66,1.48),
               np.clip(np.log(max(.061,upcoming)/.31),-1.66,1.48),position].astype('f')

@lru_cache(1)
def weights():
    with np.load(Path(__file__).resolve().parents[1]/'models'/(NAME+'.npz'),allow_pickle=False) as f:
        return dict(f)

def raw(x,w=None):
    if w is None:w=weights()
    h=(x-w['mean'])/w['scale']
    for j in range(3):
        h=h@w['w'+str(j)]+w['b'+str(j)]
        if j<2:h*=expit(h)
    return h

def previous(state):
    # Discrete feedback prevents mistakes in generated level from building up.
    return np.eye(STATES+1,dtype='f')[state]

def estimate(x,w=None):
    h=raw(x,w)
    marg=softmax(h[:,:STATES],axis=1)
    pred=h[:,STATES:].reshape(len(x),STATES,-1)
    return marg,pred
