"""Short-range evidence about held chords in incomplete guitar strokes.

The analyzer keeps the bass register. A quiet bass sounded once in several
brushes can disambiguate an otherwise identical three-note upper structure.
All candidate roots use the same weights, including the temporal layers.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import fft,ndimage
from scipy.special import expit,softmax
from . import sonority
from .features import mono,change_rate

RATE=12000
HOP=RATE//10
FFT=4096
MODEL='registers_1'
K=sonority.K

@lru_cache(4)
def bank(size):
    # Sample on both sides of the fret. A note in a partially released
    # bend should not abruptly disappear or vote for both neighbours.
    pitch=np.arange(36,108)
    f=440.*2.**((pitch-69)/12.)
    ix=np.clip(np.rint(f[:,None]*2.**(np.arange(-10,11)/144.)*FFT/RATE).astype(int),1,FFT//2-1)
    w=np.exp(-.5*(np.arange(-10,11)/3.7)**2)
    return np.hanning(size).astype('f'),ix,w.astype('f')

def energy(y,n,size):
    window,ix,w=bank(size)
    # Window centres measure the body of attacks, not the previous bin.
    pad=np.pad(y,(size//2,HOP+size//2))
    frame=np.lib.stride_tricks.sliding_window_view(pad,size)[HOP//2::HOP][:n]
    out=[];low=[];strength=[]
    for a in range(0,n,128):
        data=frame[a:a+128]
        z=abs(fft.rfft(data*window,n=FFT,axis=1))*(4./size)
        p=z[:,ix]
        at=(p*w).max(axis=2)
        side=np.minimum(p[:,:,:4].mean(2),p[:,:,-4:].mean(2))
        rise=np.clip(at-.83*side,0.,None)
        # Require a resolved peak for the very low end. There is no
        # global threshold on bass loudness relative to the upper chord.
        gain=z[:,19:980].max(1,keepdims=True).clip(.00005)
        sharp=(rise/gain)**.48
        h=(sharp[:,4:28] * np.linspace(1.,.68,24,dtype='f')).reshape(-1,2,12)
        bass=np.roll(h.max(1),4,axis=-1)
        low.append(bass/(.26+bass.max(1,keepdims=True)))
        out.append(sharp.reshape(-1,6,12))
        strength.append(gain)
    band=np.concatenate(out)
    a=np.concatenate(strength)
    active=np.clip(a/(.00006+ndimage.maximum_filter1d(a,17,axis=0)),.005,1.)**.31
    return np.concatenate([band,np.concatenate(low)[:,None,:]],1)*active[:,:,None]

def features(y,rate,raw):
    coarse=sonority.describe(raw)
    v=change_rate(mono(y),rate,RATE)
    n=len(coarse)
    long=energy(v,n,3000)
    short=energy(v,n,1488)
    return np.concatenate((coarse,long,short),1).astype('f')

@lru_cache(1)
def weights():
    with np.load(Path(__file__).resolve().parents[1]/'models'/(MODEL+'.npz'),allow_pickle=False) as f:
        return dict(f)

def shift(x,d):
    return x[np.clip(np.arange(len(x))+d,0,len(x)-1)]

def changes(x):
    # Change evidence is independent of the named chord and of transposition.
    a=x[:,np.r_[0:12,18:32]]
    def distance(u,v):
        product=(u*v).sum(-1)
        scale=np.sqrt((u*u).sum(-1)*(v*v).sum(-1))
        return np.concatenate((1.-(product+.015)/(scale+.015),abs(u-v).max(-1)),1)
    rows=[]
    for k in (1,2,4):
        left=np.mean([shift(a,-i) for i in range(1,k+1)],0)
        right=np.mean([shift(a,i) for i in range(k)],0)
        rows.append(distance(left,right))
    return np.concatenate(rows,1)

def predict(x,w=None):
    if w is None:w=weights()
    def layer(z,i,silu=True):
        h=z@w['w'+str(i)]+w['b'+str(i)]
        return h*expit(h) if silu else h
    delta=changes(x)
    boundary=layer(layer(delta,0),1,False)[:,0]
    h=sonority.aligned(x)
    h=layer(layer(h,2),3).reshape(len(x),12,-1)
    pooled=pool(h,boundary)
    y=layer(layer(np.concatenate([h,pooled],axis=-1),4),5,False)
    return y[:,:,:K].reshape(len(x),12*K),boundary,y[:,:,K:]

def pool(h,boundary):
    # Decay across uncertain divisions instead of a single hard cut.
    p=expit(boundary-1.05)
    total=h.copy()
    norm=np.ones(len(h),'f')
    for direction in (-1,1):
        w=np.ones(len(h),'f')
        for k in range(1,11):
            j=direction*k
            b=shift(p,j+int(direction<0))
            inside=(np.arange(len(h))+j>=0)&(np.arange(len(h))+j<len(h))
            w=w*(.94-.832*b)*inside
            norm+=w
            total+=shift(h,j)*w[:,None,None]
    return total/norm[:,None,None]
