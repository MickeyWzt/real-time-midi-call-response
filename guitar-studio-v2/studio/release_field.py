"""Joint damping, volume and pick noise for a moving guitar hand.

The six strings share a mixture state. The state is estimated from a
path of grips, gaps, pressure, contact times and intended ringing time.
A string may be muted earlier than its neighbour or continue to ring
through a pluck on a different string. The next attack on that string
is always an upper bound. No recorded sound is used by this predictor.
"""
from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import softmax,expit
from .strings import TUNING

MODEL='release_1'
K=7
D=3
AXES=np.asarray([.41,.57,.45],'f')
def features(t,pitch,offset,up,level,length):
    """Slots are fixed physical strings. An absent string is encoded by zero."""
    mask=pitch>0
    n=len(t)
    i=np.arange(n)[:,None]
    j=np.arange(6)[None,:]
    nxt=np.minimum.accumulate(np.where(mask,i,n)[::-1],0)[::-1]
    earlier=np.maximum.accumulate(np.where(mask,i,-1),0)
    after=np.roll(nxt,-1,axis=0);after[-1]=n
    before=np.roll(earlier,1,axis=0);before[0]=-1
    a=after.clip(max=n-1)
    b=before.clip(min=0)
    wait=np.where(after==n,2.,(t[a]-t[:,None]+offset[a,j]))
    since=np.where(before<0,2.,t[:,None]-t[b]-offset[b,j])
    following=np.where(after==n,0.,pitch[a,j]-pitch)
    previous=np.where(before<0,0.,pitch[b,j]-pitch)
    gap=np.diff(t,append=t[-1]+max(.37,length[-1]))
    gapback=np.diff(t,prepend=t[0]-.65)
    def log(x):return np.log(x.clip(.038,1.8)/.31)
    po=np.cumsum(mask,1)
    count=mask.sum(1).clip(1)
    frets=pitch-np.asarray(TUNING)
    g=gap[:,None]
    strength=level.clip(.1,2.3)
    local=np.stack([mask,po==1,po==count[:,None],(pitch-56.)/10.,frets/7.,
            frets==0,offset/.017,previous/5.,following/5.,
            log(since),log(wait),wait/(g+.03)<1.23,
            previous==0,following==0],-1)
    global_=np.column_stack([log(gap),log(gapback),log(length),
        np.log(length.clip(.038)/gap.clip(.038)),np.log(strength),
        up,(count-3.)*.62,offset.max(1)/.027,
        np.sum(mask&(wait<g+.047)&(following!=0),1)/count,
        np.sum(mask&(since<gapback[:,None]+.06)&(previous==0),1)/count])
    around=lambda h:global_[np.clip(np.arange(n)+h,0,n-1)]
    x=np.c_[(local*mask[:,:,None]).reshape(n,-1),global_,around(-1),around(1)]
    return x.clip(-3.,3.).astype('f'),wait

@lru_cache(1)
def weights():
    with np.load(Path(__file__).resolve().parents[1]/'models'/(MODEL+'.npz')) as saved:
        return dict(saved)

def predict(x,w=None):
    if w is None:w=weights()
    h=((x-w['mean'])/w['std']).clip(-4.,4.)
    for k in range(3):
        a=h@w[f'w{k}']+w[f'b{k}']
        if k==2:return a
        h=a*expit(a)

def moments(out):
    a=out[:,K:].reshape(len(out),K,6,D,2)
    mean=a[...,0]*AXES
    std=(.098+1.36*expit(a[...,1]))*AXES
    return softmax(out[:,:K],axis=-1),mean,std
