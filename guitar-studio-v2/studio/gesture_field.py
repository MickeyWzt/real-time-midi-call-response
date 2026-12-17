"""Local coordination between the hands over successive cycles.

All times are measured. A learned distribution has separate support
for contact, pitched sound, bass and upper strings. A weak direction
posterior is not permission to randomly reverse the player's sweep.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage,signal,fft
from scipy.special import softmax,expit
from .features import change_rate,mono
from . import touchmap

MODEL='course_1'
CHAIN='course_2'
# Rest, unpitched movement, isolated low / high, upper brush,
# pinched or brushed bass with the treble.
REST=0
DRY=1
LOW=2
HIGH=3
TREBLE=4
BOTH=5
GROUPS=6
# Input for every time interval: activity, pressure, mute likelihood,
# timing, direction, pitch confidence, six contact probabilities,
# six independent sustain ratios and six relative string levels.
WIDTH=24
# Predicted physical controls for each class.
DIM=15
HISTORY=3

def measure(raw,times):
    # The same information is available for a recorded player and for
    # a training source, even when note transcription misses a brush.
    grid=raw.reshape(len(raw),2,80)
    t=np.rint(np.asarray(times)*100).astype(int)
    if not len(t):return np.empty((0,WIDTH),'f')
    t=t.clip(0,len(grid)-1)
    level=np.linalg.norm(grid[:,0],axis=1)
    peak=ndimage.maximum_filter1d(level,9,origin=-3)[t]
    # Fixed scale over a local past window. The +.10s support is
    # inside the label guard used for all development comparisons.
    base=ndimage.maximum_filter1d(level,509,origin=244,mode='nearest')[t]*.68
    power=(peak/(base+.000001)).clip(.001,2.4)
    v=touchmap.detect(np.log(grid.clip(1.e-7)),t).astype('f')
    return np.c_[np.ones(len(t)),np.log(power)/1.27,np.zeros(len(t)),np.zeros(len(t)),
              2.*v[:,18]-1.,np.max(v[:,6:12],1),v[:,6:18],v[:,:6]].astype('f')

def transient(raw,known):
    """Unpitched attacks between labelled strums. Exclude isolated
    fluctuations in steady resonances and the pick's own initial transit.
    """
    f=raw.reshape(len(raw),2,80)[:,0]
    level=np.linalg.norm(f,axis=1)
    local=ndimage.maximum_filter1d(level,509,origin=244,mode='nearest')*.68
    if max(local,default=.0)<=.00001:return []
    flux=np.linalg.norm(np.maximum(.0,f[2:]-f[:-2]),axis=1)
    r=np.r_[0.,0.,flux]
    marks=signal.find_peaks(r,height=.047*local,distance=8)[0]
    times=np.asarray(known)
    out=[]
    for i in marks:
        ref=local[i]
        if i<9 or i+10>len(r):continue
        at=i*.01-.008
        if np.min(abs(times-at),initial=1.)<.076:continue
        pre=np.percentile(level[i-8:i-1],28)
        peak=max(level[i-1:i+6])
        if (peak>.053*ref and peak<.74*ref and peak>1.56*pre and
                r[i]>.27*peak and np.median(level[i+5:i+9])<.82*peak):
            out.append(at)
    return out

def grid(times,rows,start,step,count,offset=.0):
    # Assign one state to a physical hand motion even if its strings
    # have slightly different annotation times.
    x=np.zeros((count,rows.shape[1]),'f')
    source=np.full(count,-1,'i')
    u=(np.asarray(times)-start-offset)/step
    fade=np.abs(np.rint(u)-u)
    ids=np.rint(u).astype('i')
    strongest=np.full(count,-1.e4)
    for j in np.where((ids>=0)&(ids<count))[0]:
        i=ids[j]
        score=.35*rows[j,1]-.71*rows[j,2]+.46*rows[j,5]-.41*fade[j]
        if score<=strongest[i]:continue
        strongest[i]=score
        source[i]=j
        x[i]=rows[j]
        x[i,3]=u[j]-i
    return x,source

def encode(previous,known,clock,change,step):
    """Pool only observed slots, never holes left by a cut."""
    active=previous[...,0]*known
    n=active.sum(0)
    count=known.sum(0).clip(1.)
    playing=n/count
    final=np.maximum.reduce([np.where(known[j]>0,j,-1) for j in range(len(known))])
    last=previous[final.clip(0),np.arange(len(final))]
    no_contact=n<.5
    total=previous.sum(0)/np.maximum(1.,n)[:,None]
    sigma=np.sqrt(np.maximum(.0,(previous**2).sum(0)/np.maximum(1.,n)[:,None]-total**2))
    global_hits=previous[active>.0]
    avg=global_hits.mean(0) if len(global_hits) else np.zeros(WIDTH)
    var=global_hits.std(0) if len(global_hits) else avg
    local=np.c_[playing,np.maximum(0.,final)/3.,count/3.,no_contact,
                 np.log(np.full(len(n),step)/.133),clock,change]
    pooled=np.r_[avg,var,active.sum()/max(1.,known.sum())]
    return np.c_[total,sigma,last,local,np.broadcast_to(pooled,(len(n),len(pooled)))].astype('f')

@lru_cache(2)
def load(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as f:
        return dict(f)
def predict(x,w=None):
    if w is None:w=load()
    h=((x-w['mean'])/w['scale']).clip(-4.,4.)
    h=h@w['wi']+w['bi']
    for i in range(3):
        z=h*expit(h)
        s=str(i)
        k=(1,2,4)[i]
        neighbourhood=np.concatenate([np.roll(z,k,axis=-2),z,np.roll(z,-k,axis=-2)],-1)
        h=h+neighbourhood@w['w'+s]+w['b'+s]
    y=(h*expit(h))@w['wo']+w['bo']
    cut=GROUPS*(DIM+1)
    base=(y[...,:GROUPS],y[...,GROUPS:cut].reshape(*y.shape[:-1],GROUPS,DIM))
    if y.shape[-1]==cut:return base
    return (*base,y[...,cut:].reshape(*y.shape[:-1],GROUPS,GROUPS))
