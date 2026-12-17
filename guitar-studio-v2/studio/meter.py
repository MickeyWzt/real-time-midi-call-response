"""Tempo likelihoods from the audio, including scratches and muted backbeats.
All features are relative to a proposed period. The scorer has no absolute
tempo, pitch class, performer index, filename, or knowledge of the input song.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy import ndimage,fft
from scipy.special import expit,softmax
from .features import SR,spectrum,mono
NAME='pulse_1'
PERIODS=np.geomspace(.292,.994,151).astype('f')
FREQ=np.array([.25,1/3,.5,.75,1.,1.25,1.5,1.75,2.,2.25,2.5,3.,3.5,4.,4.5,5.,6.,7.,8.])
LAGS=np.array([.25,1/3,.5,2/3,.75,1.,1.25,1.5,1.75,2.,2.5,3.,3.5,4.,5.,6.,7.,8.])
FFT_SIZE=4096

def activations(logx):
    # Banded spectral changes, including short unpitched sounds and changes
    # in resonance. Mean subtraction operates within a single take.
    X=logx.reshape(len(logx),2,80)
    x=X[:,0,:]
    floor=ndimage.maximum_filter1d(x.max(1),size=41,mode='nearest')
    base=np.maximum(x,floor[:,None]-6.)
    flux=np.maximum(.0,base-np.roll(base,2,axis=0))
    flux[:2]=.0
    energy=np.maximum(.0,x.max(1)-np.percentile(x.max(1),9))
    power=np.exp(np.clip(x,-17,2))
    sharp=np.maximum(.0,power-np.roll(power,2,axis=0))**.52
    sharp[:2]=.0
    return np.stack((flux.mean(1),sharp[:,:39].mean(1),sharp[:,39:].mean(1),energy),axis=1).astype('f')

def field(a):
    x=a.copy()
    x[:,:3]=np.minimum(x[:,:3],1.75*np.percentile(x[:,:3],96,axis=0))
    x-=np.mean(x,axis=0)
    x/=np.sqrt(np.mean(x*x,axis=0)+1.e-8)
    z=np.abs(fft.rfft(x,n=FFT_SIZE,axis=0))
    amps=z/np.sqrt(len(a))
    ac=fft.irfft(z*z,n=FFT_SIZE,axis=0)[:1050]/len(a)
    return amps.astype('f'),ndimage.gaussian_filter1d(ac,1.,axis=0)

def sample(y,t):
    j=np.clip(t,0.,len(y)-1.001)
    i=j.astype(np.int32)
    return y[i]+(y[i+1]-y[i])*(j-i)[...,None].astype('f')

def describe(view,periods=PERIODS):
    z,r=view
    fh=FFT_SIZE*.01*FREQ[None,:]/periods[:,None]
    ah=100.*periods[:,None]*LAGS[None,:]
    h=sample(z,fh)
    a=sample(r,ah)
    # Contrast against neighbouring tempos helps on irregular off-beats.
    contrast=h-.5*(sample(z,fh*.948)+sample(z,fh*1.052))
    ar=a-.5*(sample(r,ah*.925)+sample(r,ah*1.075))
    return np.concatenate([np.log1p(h),np.arcsinh(contrast),a*4,ar*4],1).reshape(len(periods),-1).astype('f')

@lru_cache(2)
def weights(name=NAME):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as f:
        return dict(f)

def score(x,w):
    a=x
    for i in range(3):
        a=a@w[f'w{i}']+w[f'b{i}']
        if i<2:a*=expit(a)
    return a[:,0]

@dataclass(frozen=True)
class Proposal:
    period:float
    confidence:float
    alternative:float
    def describe(self):
        return dict(period=round(self.period,5),bpm=round(60./self.period,2),
                    concentration=round(self.confidence,3),alternate_bpm=round(60./self.alternative,2))

def predict(a,w=None):
    if len(a)<287 or np.max(a[:,:3])<.002:return None
    v=field(a[-1440:])
    z=score(describe(v),weights() if w is None else w)
    probs=softmax(z)
    neighborhood=np.convolve(probs,np.ones(9),'same')
    k=int(np.argmax(neighborhood))
    i=np.abs(np.arange(len(probs))-k)<5
    alt=neighborhood.copy()
    alt[np.abs(np.arange(len(probs))-k)<10]=0.
    return Proposal(float(np.average(PERIODS[i],weights=probs[i])),
                     float(neighborhood[k]),float(PERIODS[alt.argmax()]))

def listen(x,sr,events,cache=None):
    if len(events)<4:return None
    a=max(0,events[-1].t+min(.28,events[-1].duration)-14.)
    b=min(len(x)/sr,events[-1].t+min(.46,events[-1].duration+.08))
    if b-a<2.87:return None
    raw=getattr(cache,'raw',None)
    if raw is not None:
        grid=raw[round(a*100):round(b*100)]
    else:
        grid=spectrum(mono(x[round(a*sr):round(b*sr)]),sr)
    return predict(activations(np.log(np.maximum(grid,1.e-7))))
