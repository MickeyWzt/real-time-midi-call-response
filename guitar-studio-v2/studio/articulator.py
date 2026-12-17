"""Causal-phrase technique analysis for single strings.

Onsets, F0 motion, damping and excitation are independent channels. A high
classifier posterior alone never joins two picked notes. Spectral and pitch
continuity are checked by the reader on the original sample clock.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.special import expit,softmax
from .flight import Track,trace,H,R
from .instrument import ROOT

CATEGORIES=('pick','staccato','palm-mute','vibrato','bend','slide','hammer','pull-off',
            'harmonic','tremolo','trill','noise','multi','re-pick','snap')
FRAMES=144
HOP=2
# Predictions are pooled over a maximum of 1.44 s from a single contact.
# Frame features are gain-normalized and relative to the first audible pitch.
def describe(c,return_pitch=False):
    n=min(FRAMES*HOP,len(c.pitch))
    rms=c.rms[:n]
    amp=max(1.e-6,float(rms.max(initial=0)))
    env=np.clip(np.log(np.maximum(rms/amp,1.e-4))*.37,-2.8,.0)
    voiced=(rms>.038*amp)&(c.clarity[:n]>.59)&(c.pitch[:n]>=37)&(c.pitch[:n]<=92)
    select=np.where(voiced)[0]
    y=np.zeros(n)
    base=.0
    if len(select):
        first=select[:15]
        base=np.median(c.pitch[first])
        y=np.interp(np.arange(n),select,c.pitch[select])-base
        y=ndimage.median_filter(y,3,mode='nearest')
    dy=np.diff(y,prepend=y[0])
    level=c.color[:n]
    tint=np.log(np.clip(level/(1.e-6+np.linalg.norm(level,axis=1,keepdims=True)),.001,1.))
    grain=np.log1p(c.rise[:n]/(np.sqrt(amp)*12.))
    h=c.partial[:n]
    slope=np.diff(env,prepend=env[0])
    dev=y-np.rint(y)
    f=np.column_stack([env,slope,c.clarity[:n],voiced,(base-60.)/20.*voiced,
           np.clip(y,-5.,5.)*.45,np.clip(y,-.7,.7)*2.2,np.clip(dy*9.,-1.8,1.8),
           np.clip(dev*4.,-2.,2.)*voiced,np.abs(dev*3.8)*voiced,
           ndimage.gaussian_filter1d(abs(dy),2).clip(0,.32)*5.,
           np.clip(c.pitch[:n]-np.rint(c.pitch[:n]),-.5,.5)*voiced,
           tint*.44,grain,h*voiced[:,None]*3.])
    # Pool neighbouring 5-ms measurements rather than decimating away
    # a velocity peak. Do not pad 'silence' as a sustained pitch.
    if n%HOP:f=np.concatenate([f,f[-1:]])
    sampled=f.reshape(-1,HOP,f.shape[1]).mean(1)
    out=np.zeros((FRAMES,f.shape[1]+1),'f')
    out[:len(sampled),:-1]=sampled
    out[:len(sampled),-1]=1.
    if return_pitch:return out,base
    return out

@lru_cache(3)
def weights(name='action'):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:return dict(z)

def run(x,w):
    valid=x[:,:,-1:]
    y=((x-w['mean'])/w['std']).clip(-5.,5.)*valid
    y=y@w['first']+w['b']
    y*=expit(y)
    y*=valid
    scales=[]
    for i,d in enumerate((1,2,4,8,16,32)):
        key=str(i)
        u=y@w['i'+key]+w['a'+key]
        u*=expit(u)
        u*=valid
        a,b,c=w['dw'+key]
        t=u*b
        t[:,d:]+=u[:,:-d]*a
        t[:,:-d]+=u[:,d:]*c
        t+=w['d'+key]
        t*=expit(t)
        y=(y+t@w['o'+key]+w['c'+key])*valid
    y=y@w['project']+w['pb']
    y*=expit(y)
    attention=softmax(np.where(valid>0,y@w['attn'],-1.e5),axis=1)
    features=np.concatenate([np.sum(y*attention[:,:,i:i+1],1) for i in range(attention.shape[-1])],-1)
    return features@w['end']+w['bias']

def classify(sections,name='action'):
    x=np.stack([describe(c) for c in sections])
    return softmax(run(x,weights(name))/1.32,axis=1)
