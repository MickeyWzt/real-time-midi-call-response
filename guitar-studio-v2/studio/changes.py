"""Predict *changes* in relative harmony, with an optional cadence target.

The same distribution can describe moving away from one chord, finding a
path to an intended destination or extending an unresolved idea. Repeated
strums and chord changes are different clocks.
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import expit,log_softmax
from .language import QUAL as SYMBOLS
from .strings import INTERVALS

QUAL=SYMBOLS[:-1]
SIZE=len(QUAL)*12
N=12
MAX_STEP=5
MODEL='changes_1'
def label(root,quality):return (root%12)*len(QUAL)+QUAL.index(quality)
def parse(i):return i//len(QUAL),QUAL[i%len(QUAL)]

@lru_cache(1)
def vocab():
    eye=np.eye(12,dtype='f')
    table=[]
    for i in range(SIZE):
        root,q=parse(i)
        pitches=[(root+d)%12 for d in INTERVALS[q]]
        table.append(np.r_[eye[root],np.eye(len(QUAL))[i%len(QUAL)],
                 np.sum(eye[pitches],axis=0),np.eye(SIZE)[i]*.68])
    return np.asarray(table+[np.zeros(len(table[0]))],'f')

def vectors(seq,minor,goal,distance):
    # Shapes: batch, recent changes, (identity, log-span, new section).
    # -1 pads the past and denotes an unconstrained future.
    k=seq[:,:,0].astype(int)
    table=vocab()
    active=(k>=0)
    roots=k//len(QUAL)
    diff=(roots-np.roll(roots,1,axis=1))%12
    motion=np.eye(12,dtype='f')[diff]*np.roll(active,1,axis=1)[:,:,None]
    motion[:,0]=0.
    m=np.broadcast_to(minor[:,None,None],(*k.shape,1))
    x=np.concatenate((table[k],motion,seq[:,:,1:],m),axis=-1)
    a=np.concatenate((minor[:,None],table[goal,:34],np.eye(MAX_STEP+1)[distance]),axis=1)
    return x.astype('f'),active,a.astype('f')

@lru_cache(1)
def weights():
    with np.load(Path(__file__).resolve().parents[1]/'models'/(MODEL+'.npz'),allow_pickle=False) as f:
        return dict(f)

def linear(z,w,name):return z@w[name+'w']+w[name+'b']
def predict(seq,minor,goal,distance,w=None):
    w=w or weights()
    x,active,a=vectors(seq,minor,goal,distance)
    u=linear(x,w,'x')
    h=np.zeros((len(x),w['hb'].size//3),'f')
    for t in range(x.shape[1]):
        r,i,v=np.split(u[:,t],3,axis=-1)
        R,I,V=np.split(linear(h,w,'h'),3,axis=-1)
        reset=expit(r+R);retain=expit(i+I)
        h=np.where(active[:,t,None],retain*h+(1.-retain)*np.tanh(v+reset*V),h)
    z=linear(np.concatenate((h,x[:,-1,:34],a),axis=1),w,'one')
    y=linear(z*expit(z),w,'head')
    return y[:,:SIZE],y[:,SIZE:]
