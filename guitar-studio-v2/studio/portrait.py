"""A single linear recording channel, estimated once for the whole set.

Compare the caller with the expected response of the same six-string
instrument playing those pitches. Discard phase, phrase order and narrow
peaks. The only transferable data are a few broad gains in dB.
"""
from __future__ import annotations
from functools import lru_cache
from dataclasses import replace
import numpy as np
from scipy import fft,signal
from . import resident,material
from .instrument import SR,bank
from .features import mono,change_rate

CENTERS=np.array(resident.HZ)
N=1536
HOP=N//4
WIN=np.hanning(N).astype('f')
BANDS=len(CENTERS)
@lru_cache(1)
def windows():
    f=fft.rfftfreq(N,1./SR).clip(22.)
    octave=np.log2(f[None,:]/CENTERS[:,None])
    W=np.exp(-.5*(octave/.217)**2)
    W[:,f<49]=0.
    W[:,f>17400]=0.
    return W.astype('f')

def spectrum(x):
    if len(x)<N:x=np.pad(x,(0,N-len(x)))
    z=np.lib.stride_tricks.sliding_window_view(x,N)[::HOP]
    a=abs(fft.rfft(z*WIN,axis=-1))**2
    return a@windows().T

def db(x):
    return 10.*np.log10(1.e-8+np.maximum(0.,x)/np.maximum(1.e-12,x.sum(-1,keepdims=True)))

def mean_power(p):
    e=p.sum(-1)
    if not len(p) or e.max()<1.e-9:return np.zeros(BANDS)
    # Reduce the leverage of one unusually hard pick stroke or a long rest.
    level=np.quantile(e[e>.007*e.max()],.83)
    use=e>level*.023
    w=(np.maximum(e[use]/level,.072)**-.41).clip(.13,3.)
    return np.average(p[use],axis=0,weights=w)

@lru_cache(500)
def unit_power(key):
    x=material.excitation(bank('steel'),key)[:round(.39*SR)]
    if len(x)==0:return np.zeros((2,BANDS))
    p=spectrum(signal.oaconvolve(x,resident.filter_for(resident.HOUSE))[:len(x)])
    first=p[:8].mean(0)
    return np.array([first,p[8:].mean(0) if len(p)>8 else first])

def expectation(events):
    lib=bank('steel')
    energy=np.zeros((2,BANDS))
    total=0.
    for g in events:
        if not g.strings:continue
        weight=np.clip(g.gain,.3,1.45)**1.25*min(g.duration+.02,.39)**.68
        weight/=len(g.strings)
        for i,(s,p) in enumerate(g.strings):
            v=(g.dynamics[i] if g.dynamics else 1.)*g.gain
            a=min(1.46,max(.35,v))
            if g.articulation in ('finger','hammer','pull-off','slide'):a*=.75
            soft=np.clip((.99-a)*1.5,.044,.84)
            hard=np.clip((a-.869)*.97,.034,.60)
            probs=soft,1-soft-hard,hard
            for j,prob in enumerate(probs):
                energy+=weight*prob*unit_power(lib.closest(s,p,j))
            total+=weight
    return energy/max(total,1.e-8)

def observation(x,sr,events):
    y=change_rate(mono(x),sr,SR)
    return observe(spectrum(y),events)

def observe(p,events):
    energy=mean_power(p)
    if energy.max()<1.e-6:return None
    window=np.zeros(len(p),bool)
    for g in events:
        a=round((g.t-.015)*SR/HOP)
        window[max(a,0):max(0,a+10)]=True
    observed=np.array([mean_power(p[use]) if np.any(use) else energy for use in (window,~window)])
    ref=expectation(events)
    if ref.max()<1.e-10:return None
    n=int(np.count_nonzero(p.sum(1)>.037*p.sum(1).max()))
    return energy,observed,ref,n

def broad(delta,confidence,sr):
    # Penalise short ripples more than a broad roll-off or a shelf.
    I=np.eye(BANDS); d=np.diff(I,axis=0); e=np.diff(d,axis=0)
    reliability=(CENTERS<.422*sr)*np.clip((CENTERS-55)/145,.38,1.)
    reliability*=np.clip((15500.-CENTERS)/5400.,.33,1.)
    gain=np.linalg.solve(np.diag(reliability+.112)+.245*d.T@d+1.23*e.T@e,
                         reliability*delta.clip(-25.,16.))
    gain-=np.mean(gain[2:11])
    high=np.clip((np.log2(CENTERS/3400.)),0.,1.)
    return np.clip(gain*confidence,-8.-11.*high,7.4+1.15*high)

def fit(obs,sr,count):
    if obs is None:return ()
    energy,hands,ref,n=obs
    confidence=np.sqrt(min(1.,.46+count*.086,.28+n/175.))
    delta=.48*(db(energy)-db(.34*ref[0]+.66*ref[1]))
    delta+=.52*np.average(db(hands)-db(ref),axis=0,weights=[.52,.48])
    return tuple(round(float(x),3) for x in broad(delta,confidence,sr))

def calibrate(x,sr,events):
    return replace(resident.HOUSE,response=fit(observation(x,sr,events),sr,len(events)))
