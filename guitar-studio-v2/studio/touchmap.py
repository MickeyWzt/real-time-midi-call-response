"""String-relative attack power inferred from mono, independent of chord name.

Normalized motion is attached to the recurring strum positions. The harmony
engine chooses fretted notes. This can inform where and how lightly the pick
crosses them, including bass strings still ringing under an upstroke.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.special import expit,softmax
from .instrument import ROOT

MODEL='touchmap_1'
OFFSETS=np.arange(-7,16)
STEPS=(1,2,4,1)
POOL=np.stack([np.exp(-.5*((OFFSETS-c)/width)**2) for c,width in
              ((-3.,2.5),(1.8,2.8),(8.,4.6))]).astype('f')
POOL/=POOL.sum(1,keepdims=True)
N=160

@lru_cache(2)
def weights(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def features(a):
    # natural log magnitude, two resolutions. Contrast against attacks
    # 30 ms earlier helps leave a ringing bass alone under an upper brush.
    level=a.max((1,2),keepdims=True)
    x=(a-level).clip(-7.,.0)
    delta=x-x[:,np.maximum(np.arange(len(OFFSETS))-3,0)]
    return np.concatenate([.52*(x+3.68),.57*delta],axis=2)

def norm(a):
    t=a-a.mean(-1,keepdims=True)
    return t/np.sqrt((t*t).mean(-1,keepdims=True)+1.e-5)

def predict(x,w):
    h=x@w['input']+w['offset']
    b,t,n=h.shape
    for i,d in enumerate(STEPS):
        z=norm(h)
        a=np.zeros((b,t,3*n),'f')
        a[:,d:,:n]=z[:,:-d]
        a[:,:,n:2*n]=z
        a[:,:-d,2*n:]=z[:,d:]
        prefix=str(i)
        y,k=np.split(a@w[prefix+'c']+w[prefix+'b'],2,-1)
        h=h+(y*expit(k))@w[prefix+'o']+w[prefix+'t']
    result=(POOL@norm(h)).reshape(b,-1)@w['pool']+w['pb']
    return (result*expit(result))@w['out']+w['ob']

def detect(log_spectrum,times):
    """Retain contact, gate and rake evidence as independent quantities."""
    a=log_spectrum.reshape(-1,N)
    index=(np.asarray(times)[:,None]+OFFSETS).clip(0,len(a)-1)
    raw=predict(features(a[index]),weights())
    power=softmax(raw[:,:6],axis=-1)
    return np.c_[power,expit(raw[:,6:])]

def listen(grid,times,*,observe=False):
    if not len(times):return []
    a=np.log(np.maximum(grid,1.e-7)).reshape(len(grid),-1)
    raw=detect(a,times)
    amp=raw[:,:6]
    prob=raw[:,6:12]
    # Keep low-energy contacts available when a light stroke is playing
    # over a much louder lower voice.
    amp=(.65*amp+.35*prob/np.maximum(.01,prob.sum(1,keepdims=True)))
    out=[tuple(map(float,row)) for row in amp]
    return (out,raw) if observe else out
