"""Analyze a whole gesture across the six strings, including non-template grips."""
from __future__ import annotations

from functools import lru_cache
import itertools
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.special import expit,softmax

from .features import SR,HOP,BANDS,spectrum
from .strings import TUNING, INTERVALS

PATH=Path(__file__).resolve().parents[1]/'models/hand.npz'
PITCHES=np.arange(40,89)
INDEX=np.array(TUNING)[:,None]+np.arange(25)-40
HARMONICS=np.clip(PITCHES[:,None]-32+np.array([-12,0,12,19,24,28]),0,BANDS-1)
OFFSETS=np.arange(-12,22,3)
POINTS=np.arange(-14,24)
# Fret 0..24. Negative example for the hand is "did not pick this string".
POSITIONS=(PITCHES[:,None]-np.array(TUNING)[None,:])
POSITION=np.stack([np.clip(POSITIONS/12.,-1.,2.), (POSITIONS>=0)&(POSITIONS<=24),
                   POSITIONS==0],axis=1).reshape(49,18).astype('f')


def partial_grid(x):
    # Refined peak positions help separate lower notes whose fundamentals are
    # closer than one unpadded Fourier bin. No other audio channels are assumed.
    k=1536
    nfft=4096
    length=(len(x)+HOP-1)//HOP
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,k//2),k)[::HOP][:length]
    window=np.hanning(k).astype('f')
    grid=np.zeros((length,BANDS),'f')
    for start in range(0,length,384):
        z=abs(fft.rfft(frames[start:start+384]*window,n=nfft,axis=1)) * (4./k)
        r,b=np.nonzero((z[:,1:-1]>=z[:,:-2])&(z[:,1:-1]>z[:,2:])&
                       (z[:,1:-1]>.009*z.max(1,keepdims=True)))
        b+=1
        left,center,right=z[r,b-1],z[r,b],z[r,b+1]
        pk=b+.5*(right-left)/np.maximum(1.e-10,2*center-left-right)
        freq=np.maximum(25.,pk*SR/nfft)
        pitch=37+12*np.log2(freq/440.)
        sigma=np.clip(32./freq,.25,.46)
        for shift in (-1,0,1):
            col=np.rint(pitch).astype(int)+shift
            val=center*np.exp(-.5*((col-pitch)/sigma)**2)
            mask=(col>=0)&(col<BANDS)
            np.maximum.at(grid,(start+r[mask],col[mask]),val[mask])
    return grid


def representation(x, raw=None):
    if raw is None:
        raw=spectrum(x,SR)
    amp=np.concatenate([raw,partial_grid(x)[:,None,:]],axis=1)
    return np.log(np.maximum(amp,1.e-8))


def clips(a,index,offsets=OFFSETS):
    t=np.asarray(index,dtype=int)[:,None]+offsets
    y=a[np.clip(t,0,len(a)-1)]
    y[(t<0)|(t>=len(a))]=-18.
    return y


def input_features(y):
    peak=np.maximum(-10.,y.max(axis=(1,2,3),keepdims=True))
    return ((np.clip(y-peak,-7,0)+4.)*.5).reshape(len(y),-1,BANDS).transpose(0,2,1)


class ArrayModel:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            self.par={k:data[k] for k in data.files}

    def _fc(self,x,name,activate=True):
        y=x@self.par[name+'_w']+self.par[name+'_b']
        return y*expit(y) if activate else y

    def _conv(self,x,name,width):
        k=len(x[0])
        pad=width//2
        padded=np.pad(x,((0,0),(pad,pad),(0,0)))
        return self._fc(np.concatenate([padded[:,i:i+k] for i in range(width)],axis=2),name)


class HandNet(ArrayModel):
    def __init__(self,path=PATH):
        super().__init__(path)

    def predict(self,y):
        h=self._conv(self._conv(input_features(y),'first',5),'second',3)
        aligned=h[:,HARMONICS].reshape(len(y),49,-1)
        coords=np.broadcast_to(POSITION,(len(y),49,18))
        z=self._fc(np.concatenate([aligned,coords],axis=-1),'notes')
        a=self._fc(z,'local',False)
        summary=self._fc(z,'summary').reshape(len(y),-1)
        context=self._fc(self._fc(summary,'context'),'out',False)
        pitch=a[:,:,0]+context[:,:49]
        frets=a[:,:,1:].transpose(0,2,1)[:,np.arange(6)[:,None],INDEX]
        strings=np.concatenate([context[:,49:55,None],frets],axis=-1)
        return pitch,strings,context[:,55:]

    def infer(self,x,frames,features=None):
        y=clips(representation(x) if features is None else features,frames)
        outputs=[]
        for start in range(0,len(y),96):
            p,f,c=self.predict(y[start:start+96])
            outputs.extend(zip(expit(p),softmax(f,axis=-1),softmax(c,axis=-1)))
        return outputs



@lru_cache(4096)
def placements(notes):
    result=[]
    # The same sounding pitches can be reached by many left-hand positions.
    # Enumerate all ordered string choices and penalize stretches at decoding.
    for strings in itertools.combinations(range(6),len(notes)):
        frets=tuple(n-TUNING[s] for s,n in zip(strings,notes))
        if min(frets)<0 or max(frets)>24:
            continue
        fingers=[f for f in frets if f>0]
        span=max(fingers)-min(fingers) if fingers else 0
        if span>5 or (len(notes)>=4 and span>4) or len(set(fingers))>4:
            continue
        indexes=np.zeros(6,dtype=int)
        indexes[list(strings)]=np.array(frets)+1
        result.append((tuple(zip(strings,notes)),indexes,span))
    return tuple(result)


@lru_cache(1024)
def chord_name(notes):
    if len(notes)<3:
        return -1,""
    pc={n%12 for n in notes}
    more={'9':(0,2,4,7,10),'m9':(0,2,3,7,10),'dim':(0,3,6),'m7b5':(0,3,6,10),
          'dim7':(0,3,6,9),'m6':(0,3,7,9),'aug':(0,4,8),'maj9':(0,2,4,7,11),'7sus4':(0,5,7,10)}
    for root in dict.fromkeys(n%12 for n in notes):
        for quality,interval in {**INTERVALS,**more}.items():
            if {(root+d)%12 for d in interval}==pc:
                return root,quality
    return -1,''


def decode(pred,prev=None):
    p,f,n=pred
    order=np.argsort(-p)[:6]
    # Positive pitches had 3.2 times the loss weight. Undo it approximately
    # before balancing pitch scores against the independent count head.
    penalty=np.log((p[order]+.0001)/(1.0001-p[order]))-1.01
    logit=np.cumsum(penalty)+.61*np.log(n+.0001)
    ids=np.argsort(-logit)
    logp=np.log(f+.00001)
    for i in ids:
        notes=tuple(sorted(int(t)+40 for t in order[:i+1]))
        if p[order[i]]<.21:
            continue
        candidates=placements(notes)
        if not candidates:
            continue
        def merit(item):
            voiced,indexes,span=item
            value=logp[np.arange(6),indexes].sum()-.22*span
            if prev:
                value-=.095*abs((prev[1]-TUNING[prev[0]])-(voiced[0][1]-TUNING[voiced[0][0]]))
            return value
        strings=max(candidates,key=merit)[0]
        root,q=chord_name(notes)
        return strings,root,q,float(p[order[i]])
    return None


@lru_cache(1)
def hand():
    return HandNet()
