"""Sparse measurements of a plucked string. No phase or waveform is saved.

A frame is a pitch deviation, levels of the first 16 modes of vibration and
four non-harmonic energy bands. Limit the number of controls for short notes.
Only the training and offline reference passes see the microphone signal.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import signal,fft
from fy.instrument import SR
from .meter import db

RATE=24000
NFFT=4096
H=16
BANDS=(70.,400.,1500.,3900.,10400.)
D=H+len(BANDS)
AT=np.array([.009,.025,.046,.075,.112,.162,.225,.307,.405,.525,.68,.864,1.10,1.40,1.79,2.24])
K=len(AT)
ORDERS=np.arange(1,H+1)
BINS=np.arange(NFFT//2+1)/(NFFT/RATE)
CENTS=np.arange(-84.,84.01,4.)
CENT_SCALE=2.**(CENTS/1200.)
CENTER=-29.


def inharmonic(f):
    # A very small increase with mode order keeps high partials from
    # collapsing to a mathematically exact, static waveform.
    return 1.+np.clip(f/300.,.65,2.)*1.85e-5*(ORDERS**2-1.)


def measured(samples,times,f0,width):
    n=len(times)
    loc=np.rint(times*RATE).astype(int)
    buf=np.pad(samples,(width//2,3*width))
    frames=np.lib.stride_tricks.sliding_window_view(buf,width)[loc]
    window=np.hanning(width).astype('f')
    mag=np.abs(fft.rfft(frames*window,NFFT,axis=1))
    # Estimate the string pitch from the first few partials together. Use
    # the annotation only to choose the neighbourhood, not the final cents.
    h=np.arange(1,6,dtype='f')
    freqs=f0[:,None,None]*CENT_SCALE[None,:,None]*h
    x=freqs*NFFT/RATE
    i=x.astype('i')
    idx=np.arange(n)[:,None,None]
    z=mag[idx,i]*(1.-(x-i))+mag[idx,i+1]*(x-i)
    norm=np.maximum(1.e-5,z.max(axis=1,keepdims=True))
    scores=(z*z/norm**1.34).sum(axis=2)
    scores*=np.exp(-.05*(CENTS/64.)**2)
    k=np.argmax(scores,axis=1)
    delta=CENTS[k]
    freq=f0*CENT_SCALE[k]
    goal=freq[:,None]*ORDERS*inharmonic(f0[:,None])
    pt=np.minimum(NFFT/2.-1.,goal*NFFT/RATE)
    qi=pt.astype(int)
    j=np.arange(n)[:,None]
    # Estimated RMS of each sinusoid. No measured phase is retained.
    amp=(mag[j,qi]*(1.-(pt-qi))+mag[j,qi+1]*(pt-qi))*np.sqrt(2.)/np.sum(window)
    amp=np.where(goal<10750.,amp,0.)
    rms=np.sqrt((frames**2@np.square(window))/np.sum(window**2)+1.e-11)
    # An analysis window can straddle contact. Limit the sum of partials.
    total=np.linalg.norm(amp,axis=1)
    amp*=np.minimum(1.04,rms/np.maximum(total,1.e-6))[:,None]
    bins=BINS[None,:]
    order=np.maximum(1.,np.rint(bins/freq[:,None]))
    err=abs(bins-order*freq[:,None])
    r=np.minimum(.395*freq[:,None],(2.2*RATE/width)+.007*bins)
    keep=err>=r
    power=np.square(mag)*(2./(NFFT*np.sum(window**2)))
    air=[]
    for lo,hi in zip(BANDS[:-1],BANDS[1:]):
        sel=(BINS>=lo)&(BINS<hi)
        noise=(power[:,sel]*keep[:,sel]).sum(1)
        # There are fewer off-harmonic bins when f0 is low. The cap avoids
        # inventing a noisy high end in that case.
        air.append(np.sqrt(noise*np.minimum(2.,1./np.maximum(.1,keep[:,sel].mean(1)))+1.e-12))
    uv=np.column_stack(air)
    uv=np.minimum(uv,rms[:,None]*np.array([.49,.43,.39,.36]))
    return np.column_stack([delta,db(amp*amp),db(uv*uv)])


def analyse(x,notes):
    """Return dB levels per contact, allowing silence before the next one."""
    times=np.array([m.time for m in notes])
    freqs=440.*2**((np.array([m.pitch for m in notes])-69.)/12.)
    until=np.minimum(np.array([m.hold for m in notes]),np.r_[times[1:],len(x)/SR]-times)
    idx,j=np.where((AT[None,:]<until[:,None]-.011)&(times[:,None]+AT[None,:]<len(x)/SR))
    frames=np.full((len(notes),K,D),np.nan)
    ds=signal.resample_poly(x.astype('f'),1,2)
    for low,high,width in [(0.,165.,2112),(165.,285.,1440),(285.,2000.,1056)]:
        selected=np.flatnonzero((freqs[idx]>=low)&(freqs[idx]<high))
        for start in range(0,len(selected),256):
            r=selected[start:start+256]
            active=idx[r]
            t=times[active]+AT[j[r]]
            frames[active,j[r]]=measured(ds,t,freqs[active],width)
    # Reference gain is arbitrary. Match overall scale via the early string
    # energy, without erasing differences in relative note strength.
    level=db((10.**(.1*frames[:,:,1:1+H])).sum(axis=2))
    in_use=level[:,1][np.isfinite(level[:,1])]
    typical=float(np.median(in_use)) if len(in_use) else CENTER
    frames[:,:,1:]+=CENTER-typical
    return frames


def error(tgt,achieved):
    ok=np.isfinite(tgt)&np.isfinite(achieved)
    change=tgt-achieved
    mask=tgt[:,:,1:]<CENTER-46.
    change[:,:,1:]=np.where(mask,np.minimum(0.,change[:,:,1:]),change[:,:,1:])
    change[:,:,0]=np.clip(change[:,:,0],-22.,22.)
    change[:,:,1:]=np.clip(change[:,:,1:],-12.,12.)
    return np.where(ok,change,0.)
