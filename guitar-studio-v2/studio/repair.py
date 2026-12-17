"""Local repairs of audited pickup glitches only. The recorded take is immutable.

An electrical impulse under a real high note should not cause its tail
to be chopped off. A discontinuous phase jump needs different treatment.
Only single, measured excitations are eligible, never live input/phrases.
"""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy import signal
from .instrument import SR

@lru_cache(1)
def marks():
    raw=json.loads((Path(__file__).resolve().parents[1]/'models/repairs.json').read_bytes())
    return {k:{tuple(map(int,f.split('-'))):a for f,a in d.items()} for k,d in raw.items()}

def bridge(x,i,pitch):
    # Drop a short corrupt interval and crossfade at the phase and energy
    # of best agreement on both sides. A few ms less source audio is far
    # preferable to a new artificial attack in the middle of a long hold.
    period=SR/(440.*2.**((pitch-69)/12.))
    n=int(min(555,max(256,1.35*period),i-50,len(x)-i-56))
    if n<86:return x
    left=i-n-13;right=i+13
    before=x[left:left+n]
    after=x[right:right+n+round(max(250,period*1.54))]
    num=signal.correlate(after,before,mode='valid',method='direct')
    power=np.cumsum(np.r_[0.,after.astype('d')**2])
    mag=power[n:]-power[:-n]+np.dot(before,before)
    sim=2.*num/np.maximum(1.e-9,mag)
    best=int(np.argmax(sim-.00008*np.arange(len(sim))))
    z=right+best
    k=np.linspace(0.,np.pi,n,dtype='f')
    w=.5-.5*np.cos(k)
    y=before*(1.-w)+x[z:z+n]*w
    # Preserve power near the join for uncorrelated motion/noise.
    y/=np.sqrt(1.-np.clip(2.-2.*sim[best],0.,1.8)*w*(1.-w)).astype('f')
    return np.concatenate((x[:left],y,x[z+n:]))

@lru_cache(1)
def impulse():
    return signal.firwin(21,7970.,fs=SR,window=('kaiser',6.2)).astype('f')

def restore(x,pitch,edits):
    if not edits:return x
    y=x.copy()
    # Smooth only a sub-millisecond region with a broadband spike.
    for i in edits:
        if i<144 or i>=len(x)-144:continue
        v=y[i-129:i+130]
        h=signal.convolve(v,impulse(),mode='valid',method='direct')
        w=np.minimum(1.,4.7*np.hanning(len(h))).astype('f')
        v[10:-10]+=(h-v[10:-10])*w
    for i in sorted((-j for j in edits if j<0),reverse=True):
        if i+94<len(y):y=bridge(y,i,pitch)
    y.flags.writeable=False
    return y

@lru_cache(56)
def edited(lib,key):
    return restore(lib.read(key),key[1],marks()[lib.name][key])

def read(lib,key):
    if key not in marks().get(lib.name,{}):return lib.read(key)
    return edited(lib,key)
