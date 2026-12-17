"""Broad microphone response after the expressive layers and room.

Attacks, extra strings and damping can change the final spectrum after
pickup selection. Use only time-averaged octave power where the two guitars
have adequate evidence. No narrow resonance or chord identity is copied.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import fft,ndimage,signal
from .features import change_rate,mono
from .imprint import min_phase

RATE=24000
EDGES=np.array([64.,135.,255.,510.,1020.,2040.,4080.,8160.,11400.])
CENTERS=np.sqrt(EDGES[:-1]*EDGES[1:])
N=1536
F=np.rint(EDGES*N/RATE).astype(int)
W=np.hanning(N).astype('f')

def observe(x,sr):
    if len(x)<.21*sr:return ()
    y=change_rate(mono(x[-sr*16:]),sr,RATE)
    f=np.lib.stride_tricks.sliding_window_view(y,N)[::452]
    z=abs(fft.rfft(f*W,axis=-1))**2
    power=np.add.reduceat(z,F,axis=1)[:,:-1]
    level=power.sum(1)
    ref=np.percentile(level,93)
    if ref<.00001:return ()
    use=level>ref*.023
    if use.sum()<7:return ()
    curve=np.sum(power[use]*(np.minimum(1.,ref*1.7/np.maximum(1.e-10,level[use]))[:,None]),axis=0)
    return tuple(map(float,10*np.log10(np.maximum(1.e-9,curve/curve.sum()))))

def adjust(y,sr,profile):
    ref=profile.octaves
    if not ref or profile.selection not in ('locked','auto',profile.family):return y
    generated=observe(y,sr)
    if not generated:return y
    a,b=np.asarray(ref),np.asarray(generated)
    # The first three bands follow register and voicing much more than
    # the microphone. Do not try to replace a missing bass by EQ.
    reliability=np.clip((np.minimum(a,b)+61.)/17.,.21,1.)
    target=ndimage.gaussian_filter1d(a-b,.57,mode='nearest')
    amt=np.array([.19,.31,.34,.45,.54,.64,.74,.83])
    if profile.family=='electric':amt*=.68
    if profile.drive>.24:amt*=.58
    if profile.family=='nylon':amt[1:3]*=1.27
    db=np.clip(target*amt*reliability,-7.2,4.2)
    # A high shelf may remove bright attack artefacts outside the input
    # bandwidth. Never boost beyond the band's observable upper limit.
    if np.max(abs(db))<.55:return y
    taps=min_phase(np.r_[0.,CENTERS,14800.],np.r_[0.,db,min(.0,db[-1])],sr,n=2048,support=548)
    if y.ndim==2:taps=taps[:,None]
    return signal.oaconvolve(y,taps,axes=0)[:len(y)].astype('f',copy=False)
