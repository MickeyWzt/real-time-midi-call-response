"""Continuous-phase synthesis of a newly performed guitar part.

Sinusoids are overlap-added in the frequency domain with a windowed
interpolation kernel. A separate stochastic field represents a speaker's
non-periodic energy. All phases and excitation noise are generated here.
"""
from __future__ import annotations
import numpy as np
from scipy import signal,ndimage,fft
from functools import lru_cache
from dataclasses import dataclass
from . import filament as m
from .features import change_rate,mono

N=4*m.HOP
OFFSET=np.arange(-5,6)
BINS=N//2+1

@lru_cache(1)
def kernel():
    # DFT of a periodic Hann centred at zero. Tabulate sub-bin offsets
    # once to avoid evaluating a trigonometric kernel per oscillator.
    d=OFFSET[None,:]-np.linspace(-.5,.5,1025)[:,None]
    def sinc(v):return np.sinc(v)/np.sinc(v/N)
    return (N*(.5*sinc(d)+.25*(sinc(d-1.)+sinc(d+1.)))).astype('f')

def overlap(spectrum):
    wave=fft.irfft(spectrum,n=N,axis=-1)
    wave=np.roll(wave,N//2,axis=-1)
    output=np.zeros((len(wave)+4)*m.HOP,'f')
    for k in range(4):
        section=wave[k::4].reshape(-1)
        output[k*m.HOP:k*m.HOP+len(section)]+=section
    return output[N//2:N//2+len(wave)*m.HOP]

def oscillators(hz,amplitude,phase):
    # Retain negative-frequency contributions near DC and Nyquist by
    # reflecting them into the positive half, with complex conjugation.
    n=len(amplitude)
    spec=np.zeros((n,BINS),'F')
    for start in range(0,n,256):
        stop=min(n,start+256)
        rows=slice(start,stop)
        ok=(amplitude[rows]>.00008)&(hz[rows]<m.RATE*.48)&(hz[rows]>36.)
        u=np.nonzero(ok)
        if not len(u[0]):continue
        bin_=hz[rows][u]*(N/m.RATE)
        center=np.rint(bin_).astype('i')
        weights=kernel()[np.rint((bin_-center+.5)*1024).astype('i').clip(0,1024)]
        at=phase[rows][u].astype('f')
        level=amplitude[rows][u]*(.5/np.sqrt(2.))
        a=weights*(level*np.cos(at))[:,None]
        b=weights*(level*np.sin(at))[:,None]
        k=center[:,None]+OFFSET[None]
        b[(k<0)|(k>N//2)]*=-1.
        k=np.where(k>N//2,N-k,abs(k))
        k+=u[0][:,None]*BINS
        size=(stop-start)*BINS
        rr=np.bincount(k.ravel(),a.ravel(),minlength=size)
        ii=np.bincount(k.ravel(),b.ravel(),minlength=size)
        spec[rows]=(rr+1j*ii).reshape(-1,BINS)
    spec[:,[0,-1]]*=2.
    return overlap(spec)

def trajectory(f,contact,launch):
    # Phase is reset only for a new excitation. Inharmonic motion within
    # one held string, including slides, keeps the oscillator continuous.
    step=(f[1:]+f[:-1])*(.5*m.STEP)
    phase=np.empty(f.shape,'d')
    phase[0]=0.
    np.cumsum(step,axis=0,dtype='d',out=phase[1:])
    for s in range(6):
        changed=np.r_[True,contact[1:,s]!=contact[:-1,s]]
        idx=np.maximum.accumulate(np.where(changed,np.arange(len(changed)),0))
        phase[:,s]-=phase[idx,s]
    return ((phase%1.)*(2.*np.pi)+launch[contact.clip(0)]).astype('f')

@lru_cache(1)
def bands():
    # Interpolate broad powers in log frequency, preserving total energy.
    freq=np.arange(BINS)*m.RATE/N
    mat=np.array([np.interp(np.log(freq.clip(1.)),np.log(m.CENTER),y)
                   for y in np.eye(m.B)],'f')
    mat[:,freq<67]=0.
    mat[:,freq>=11500]=0.
    mat/=mat.sum(1,keepdims=True).clip(.2)
    w=np.hanning(N+1)[:-1].astype('f')
    return mat,w

def unvoiced(power,rng):
    curve,hann=bands()
    level=np.sqrt((power@curve).clip(0.))
    phase=rng.uniform(-np.pi,np.pi,size=level.shape).astype('f')
    # Independent phase across frames. Sum of squared overlapping Hann
    # weights is 1.5. Each complex line in a real IFFT contributes twice.
    q=level*(N/np.sqrt(3.))*np.exp(phase*1j)
    x=fft.irfft(q,n=N)
    x*=np.roll(hann,N//2)
    return overlap(fft.rfft(x))

def measured_style(x,sr):
    a=change_rate(mono(x[-16*sr:]),sr,m.RATE)
    if len(a)<m.RATE*.42:return ()
    def trace(n,size):
        w=np.hanning(n).astype('f')
        at=np.rint(m.EDGE*size/m.RATE).astype(int)
        window=np.lib.stride_tricks.sliding_window_view(np.pad(a,n//2),n)[::m.HOP]
        y=abs(fft.rfft(window*w,size,axis=-1))**2*(2./(size*np.sum(w*w)))
        return np.sqrt(np.add.reduceat(y,at,axis=1)[:,:-1].clip(1.e-13))
    long=trace(m.LONG,m.FFT)
    fast=trace(m.QUICK,512)
    scale=float(np.percentile(np.linalg.norm(fast,axis=1),93))
    if scale<1.e-5:return ()
    return tuple(map(float,m.timbre(m.db(long/scale).clip(m.FLOOR,24.),m.db(fast/scale).clip(m.FLOOR,24.))))

def analysis(rows,n,style,w=None):
    v,key,hold,index=m.guide(rows,n)
    spectral=m.geometry(v,key)
    if w is None:w=m.weights()
    reference=np.asarray(style,'f') if len(style) else w['style']
    tone,air,bend=m.prediction(spectral,reference,w)
    return v,key,hold,index,tone,air,bend

def perform(rows,n,info,seed=0,air_level=.62,tuning=.0,bend_amount=.86,pitch_path=None,
            original=None):
    v,key,hold,contact,tone,air,bend=info
    if not len(rows):return np.zeros(n,'f')
    rng=np.random.default_rng(seed)
    # Use predicted pitch locally. Larger movements are explicit and
    # cannot be replaced by an unconditioned waver.
    motion=ndimage.gaussian_filter1d(bend,1.15,axis=0)*bend_amount
    if pitch_path is not None:motion+=pitch_path
    f=m.partials(key+motion+float(tuning)*.01,np.arange(6)).astype('f')
    init=rng.uniform(-np.pi,np.pi,size=(len(rows),m.K))
    phase=trajectory(f,contact,init)
    # A short taper down after the measured lift. No tone from an idle
    # string at a time before its first physical excitation.
    gate=np.minimum(1.,hold**1.96*1.16)
    attack=(contact>=0)&(v[...,9]>.98)
    gate=np.where(attack,.80*gate,gate)
    tone=m.undb(tone.clip(-89.,6.))*gate[...,None]
    tone*=np.clip((m.RATE*.48-f)/960.,.0,1.)
    sound=oscillators(f,tone,phase)
    presence=ndimage.maximum_filter1d(hold.max(1),7,origin=3,mode='constant')
    noise=m.undb(air.clip(-86.,1.))
    noise*=np.clip(presence*1.4,.0,1.)[:,None]
    noise*=np.float32(air_level)
    field=unvoiced(noise*noise,rng)
    # Centred synthesis windows must not emit an artificial pickup
    # before the first string is actually set in motion.
    start=max(0,int(np.min(rows[:,0])*m.RATE))
    stop=min(len(field),start+int(.002*m.RATE))
    for audio in (sound,field):
        audio[:start]=0.
        if start<stop:audio[start:stop]*=np.linspace(0.,1.,stop-start)
    result=sound+field
    if original is not None:original.update(tonal=sound,air=field)
    return result[:n]
