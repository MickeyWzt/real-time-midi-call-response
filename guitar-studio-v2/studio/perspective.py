"""Estimate capture distance from guitar envelope modulation and decay.

The gain is an operational rendering control calibrated against measured
reflection tails. It is not an absolute physical distance to the microphone.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import fft,ndimage,signal
from scipy.special import expit
from .features import mono,change_rate

BASE=Path(__file__).resolve().parents[1]/'models'
NAME='distance_1'
RATE=12000
FFT=384
HOP=72
BANDS=np.array([2,6,10,17,27,41,59,84,119,162])
W=np.hanning(FFT).astype('f')

def descriptors(x):
    if len(x)<RATE:x=np.pad(x,(0,RATE-len(x)))
    frames=np.lib.stride_tricks.sliding_window_view(x,FFT)[::HOP]
    a=abs(fft.rfft(frames*W,axis=1)).clip(.0000001)
    e=np.sqrt(np.add.reduceat(a**2,BANDS,axis=1))
    level=np.linalg.norm(e,axis=1)
    db=lambda v:np.log(np.maximum(v,1.e-8))*8.68588964
    ref=np.maximum(np.percentile(e,93,axis=0),1.e-6)
    local=db(e/ref).clip(-72.,12.)
    full=db(level/max(1.e-7,np.percentile(level,92))).clip(-83.,10.)
    active=full>max(-41.,min(-19.,np.percentile(full,6)-2.))
    if active.sum()<12:active[:]=True
    body=full>-23.
    if body.sum()<12:body=active
    chunks=[db(ref/ref.max()),np.percentile(full,[2,9,27,50,72,96,100])]
    shape=db(e/np.maximum(level[:,None],1.e-7)).clip(-87.,0.)
    chunks.extend([shape[body].mean(0),shape[body].std(0),np.percentile(local[active],17,axis=0)])
    rise=np.maximum(0,local[2:]-local[:-2])
    peaks=signal.find_peaks(rise[:,1:8].mean(1)+.49*np.maximum(.0,np.diff(full)[1:]),distance=16)[0]+1
    peaks=peaks[(peaks>4)&(peaks+28<len(a))&(full[peaks]>-32.)]
    if not len(peaks):peaks=np.array([np.argmax(level[5:-29])+5])
    baseline=np.maximum(local[peaks],local[peaks+3])
    for k in (-4,2,5,11,24):
        z=(local[peaks+k]-baseline).clip(-34.,14.)
        chunks.extend([np.mean(z,0),np.std(z,0)])
    for lag in (1,3,9,25):
        diff=(local[lag:]-local[:-lag])[active[lag:]&active[:-lag]]
        if not len(diff):diff=local[lag:]-local[:-lag]
        change=diff.clip(-20.,20.)
        chunks.extend([np.mean(abs(change),0),np.sqrt(np.mean(np.minimum(.0,change)**2,0)),
             np.mean(np.maximum(.0,change)**2,0)**.5,np.percentile(change,8,axis=0)])
    for lag in (1,4,12):
        v=a/np.maximum(level[:,None],1.e-7)
        spread=abs(v[lag:]-v[:-lag])
        changes=np.sqrt(np.add.reduceat(spread**2,BANDS,axis=1))
        near=db(changes[body[:-lag]]).clip(-81.,20.)
        if not len(near):near=db(changes)
        chunks.extend([np.mean(near,0),np.std(near,0)])
    # Onsets and gaps are paired within this recording. Squared kurtosis or
    # the raw silence fraction alone would confuse staccato with a dry room.
    crest=np.max(abs(frames),1)/(np.sqrt(np.mean(frames**2,axis=1))+.0000001)
    chunks.extend([np.percentile(crest[body],[8,44,75,95]),np.percentile(np.diff(full),[5,10,23,70,88,96])])
    return np.concatenate(chunks).astype('f')

@lru_cache(2)
def weights(name=NAME):
    with np.load(BASE/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def scores(x,w=None):
    w=weights() if w is None else w
    z=np.clip((x-w['mean'])/w['std'],-5.,5.)
    for k in range(3):
        z=z@w['w'+str(k)]+w['b'+str(k)]
        if k<2:z=z*expit(z)
    return expit(z)

@dataclass(frozen=True)
class Space:
    wet:float=.0
    phone:float=.0
    distance:float=.0
    support:float=.0
    shape:int=0
    def public(self):
        return dict(tail_mix=round(self.wet,4),phone=round(self.phone,3),
                    estimated_mix=round(self.distance,3),support=round(self.support,3),pair=int(self.shape))

def hear(y,sr,family,playing,prev=None):
    if len(y)<.74*sr:return Space()
    x=change_rate(mono(y[-13*sr:]),sr,RATE)
    n=min(len(x),round(4.12*RATE))
    spans=np.unique(np.linspace(0,len(x)-n,min(5,max(1,int(np.ceil(len(x)/(.81*n))))),dtype=int))
    examples=[descriptors(x[i:i+n]) for i in spans if np.max(abs(x[i:i+n]),initial=0.)>.00004]
    if not examples:return Space()
    raw=scores(np.stack(examples))
    wet,phone,transient=np.median(raw,axis=0)
    support=float(np.clip(1.-np.std(raw[:,0])*2.63,.33,1.)*min(1.,.19+len(x)/(.001+2.6*RATE)))
    estimate=float(wet)
    amount=float(np.clip((estimate-.09)*1.05,.0,.82))
    if family=='steel':amount=max(amount,float(.84*phone**1.16))
    if family=='nylon':amount=max(.082,amount*.80)
    if family=='electric':amount*=.52
    if prev is not None and prev.support>.6 and abs(prev.wet-amount)<.32:
        amount=.48*prev.wet+.52*amount
    q=float(np.clip(amount*(.38+.62*support),.0,.90))
    return Space(q,float(phone),estimate,support,int(np.clip(np.rint(q*3.9),0,3)))

@lru_cache(1)
def rooms():
    with np.load(BASE/'reflections.npz',allow_pickle=False) as src:return src['pair']

def mix(dry,s,side=0):
    if s.wet<.023:return dry
    ir=rooms()[s.shape,int(side)]
    y=signal.oaconvolve(dry,ir)[:len(dry)]
    # The same speaker has a different transfer at each note. Calibrate
    # using the played spectrum, not noise or a nominal cabinet amplitude.
    drypower=np.dot(dry,dry)
    wavepower=np.dot(y,y)
    k=np.clip(np.sqrt(drypower/max(.0000001,wavepower)),.32,2.8)
    return dry+np.float32(k*s.wet)*y
