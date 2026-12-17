"""The upper voice as an interval process conditioned on harmonic motion.

Neither a piece identity nor a list of suggested pitches is stored. States
from different possible fingers can be advanced in one batch. Musical
time is local to the phrase and expressed in units of the heard pulse.
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import expit,log_softmax
from .strings import INTERVALS

MODEL='cantus_1'
QUALITY={**INTERVALS,'m7b5':(0,3,6,10),'m6':(0,3,7,9),'o7':(0,3,6,9),
        'sus7':(0,5,7,10),'9':(0,2,4,7,10),'maj9':(0,2,4,7,11),'m9':(0,2,3,7,10),
        '7b9':(0,1,4,7,10),'7#9':(0,3,4,7,10),'7#5':(0,4,8,10),'mMaj7':(0,3,7,11)}
ALL=tuple(QUALITY)
K=15
PC=np.arange(12)
BINS=np.arange(-K,K+1)
CHORD=np.array([np.isin(PC,v) for v in QUALITY.values()],'f')
def code(q):
    return ALL.index(q) if q in QUALITY else 0
def chord_features(r,q,p):
    steps=(p-r).astype(int)%12
    covered=CHORD[q[:,None],(steps[:,None]+PC)%12]
    return np.c_[np.eye(12,dtype='f')[steps],covered]
def clock(t):
    u=np.pi*2*t
    return np.c_[np.cos(u),np.sin(u),np.cos(u*.25),np.sin(u*.25),
                 np.cos(u*.5),np.sin(u*.5)]
def encoded(history,changes,meta):
    # history: five preceding melodic pitches. changes: previous,
    # present and anticipated root and quality. meta: tonic, major /
    # minor, beat, previous, current and next spacing, finger density.
    p=history[:,-1]
    intervals=np.diff(history,axis=1).clip(-12,12)
    tonic,minor,t,g0,g1,g2,density=meta.T
    gaps=np.log(np.maximum(.059,meta[:,3:6])).clip(-2.7,2.8)
    a,b,c=changes.transpose(1,0,2).astype(int)
    z=np.column_stack([intervals/5.,np.sign(intervals),abs(intervals)/5.,
        np.eye(25)[(intervals[:,-1]+12).astype(int)],
        np.eye(12)[((p-tonic).astype(int))%12],minor,
        np.mean(intervals==0,1),np.ptp(history,axis=1)/6.,
        clock(t),gaps,gaps[:,1:]-gaps[:,:-1],density,
        (a[:,0]==b[:,0]),(c[:,0]==b[:,0]),(a[:,1]==b[:,1]),
        (c[:,1]==b[:,1]),chord_features(*a.T,p),
        chord_features(*b.T,p),chord_features(*c.T,p)])
    return z.astype('f')

@lru_cache(3)
def weights(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz')) as f:
        return dict(f)

def logits(x,w=None):
    if w is None:w=weights()
    h=x*w['scale']
    for j in range(3):
        a=h@w['w'+str(j)]+w['b'+str(j)]
        a=a*expit(a)
        h=a if not j else h+a
    return h@w['out']+w['bias']

def probabilities(x,w=None):
    out=logits(x,w)
    n=len(BINS)
    # A second, register-independent distribution facilitates small
    # surrounding movements when the hand cannot take an octave leap.
    q=log_softmax(out[:,:n],axis=1)
    pc=log_softmax(out[:,n:n+12],axis=1)
    return log_softmax(.86*q+.18*pc[:,BINS%12],axis=1)
