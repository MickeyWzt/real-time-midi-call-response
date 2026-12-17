"""Synthesize the non-tonal part of each movement using predicted spectra.

Use sparse contact impulses across frequency bands plus a diffuse component.
The new texture has its own carrier phase, correlated across windows. It is
only a deficit fill: do not stack a fresh noisy transient onto an existing
loud pick. The conditioning has no access to the player waveform.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import ndimage,fft
from .features import change_rate
from . import residue as r
from .instrument import SR

@lru_cache(1)
def matrices():
    f=fft.rfftfreq(r.N,1./r.RATE)
    edges=r.EDGES
    area=np.diff(r.BINS)
    # Smooth responses between centres. Unit variance white input has
    # expected energy of 2/N per real FFT bin.
    slope=np.column_stack([np.interp(f,r.FREQ,v) for v in np.eye(r.BANDS)])
    taper=np.clip((f-510)/420.,0.,1.)*np.clip((11200.-f)/1800.,0.,1.)
    slope*=taper[:,None]*np.sqrt(r.N/(2.*area[None,:]))
    return slope.T.astype('f')

def carrier(length,rng):
    # A varying contact is impulsive. Keep a quiet diffuse component between
    # contacts so repeated upstrokes do not re-trigger an identical click.
    z=rng.standard_normal(length,dtype=np.float32)
    p=rng.random(length,dtype=np.float32)
    rare=(p<.022)
    z[rare]*=4.3
    return z*.843

def synthesize(strength,n,rng):
    count=len(strength)
    end=(count-1)*r.H+r.N
    raw=carrier(end,rng)
    win=np.sqrt(r.WINDOW)
    frames=np.lib.stride_tricks.sliding_window_view(raw,r.N)[::r.H]
    noise=fft.rfft(frames*win,axis=1)
    amplitude=strength@matrices()
    shaped=fft.irfft(noise*amplitude,r.N,axis=1)
    out=np.zeros(end,'f')
    # Four interleaved contiguous lanes sum to a constant overlap gain.
    for i in range(4):
        z=(shaped[i::4]*win*.5).ravel()
        at=i*r.H
        out[at:at+len(z)]+=z
    return out[r.N//2:r.N//2+n]

def budget(real,expected,events,profile,rng):
    n=len(real)
    t=np.arange(n,dtype='f')/r.FPS
    a=np.asarray([g.t for g in events])
    off=a+np.asarray([max((g.duration,*g.string_hold)) for g in events])
    j=(np.searchsorted(a,t,side='right')-1).clip(0,len(a)-1)
    age=t-a[j];release=t-off[j]
    lead=np.where(j+1<len(a),a[np.minimum(len(a)-1,j+1)]-t,1.5)
    impact=np.exp(-.5*(age/.041)**2)
    loose=np.exp(-.5*(release/.051)**2)
    coming=np.exp(-.5*(lead/.039)**2)
    width=np.asarray([len(g.strings) for g in events])[j]
    electric=profile.family=='electric'
    # Play near the median. A strongly accented note and a hand moving
    # onto a new string can momentarily use a higher transient quantile.
    v=rng.uniform(-.19,.35,len(a))[j]
    scale=np.clip(v+.24*impact+.23*loose+.18*coming,-.32,.71)[:,None]
    median=expected[:,1,:]
    high=np.where(scale>0,expected[:,2,:],expected[:,0,:])
    wanted=median+abs(scale)*(high-median)
    # Values below the attack's own noise estimate are left alone.
    amp=real[:,0];diffuse=real[:,1+r.BANDS:]
    fixed=wanted[:,1+r.BANDS:]
    peak=wanted[:,1:1+r.BANDS]
    grade=np.array([0.,0.,.48,.66,.82,.91,.98,1.,.93,.82],'f')
    phase=np.clip((width-1.)*.22,0.,1.)
    # Relative dB budget. The low bins still contain pitched fundamentals
    # and changing high harmonics. Do not convert them into white noise.
    cap=np.array([-80,-80,-39,-36,-36,-37,-39,-40,-42,-45],'f')
    if electric:cap-=np.array([0.,0.,3.,3.,2.,2.,1.,0.,0.,0.])
    context=np.maximum(amp,np.minimum(wanted[:,0],amp+8.))
    cap=cap+np.minimum(7.,impact*6.+loose*3.7+coming*2.2+phase*2.)[:,None]
    level=np.minimum(fixed,peak-1.6)
    floor=np.maximum(-73.,-.57*np.maximum(0.,release-.018)*200.-51.)
    limit=np.maximum(context,floor)[:,None]+np.minimum(cap,-23.)
    target=np.minimum(level,limit)
    strength=np.sqrt(np.maximum(.0,10.**(.1*target)-10.**(.1*diffuse)))
    # Prevent isolated background noise after the last finger lift.
    pad=np.maximum(.0,release-.086)
    gate=np.maximum(np.exp(-pad/.115),coming)
    strength*=gate[:,None]*grade
    return (ndimage.gaussian_filter1d(strength,.57,axis=0)*np.float32(.87)).astype('f')

def perform(y,notes,profile,seed):
    stamp=getattr(profile,'detail',None)
    if not stamp or not stamp.descriptor or not notes or profile.drive>.39:return y
    if profile.selection not in ('auto','locked',profile.family):return y
    if len(y)>SR*23:
        from dataclasses import replace
        # Overlap the output of long file renders without retaining dense
        # per-frame matrices for the entire recording.
        out=y.copy()
        for start in range(0,len(y),SR*18):
            a=max(0,start-SR);b=min(len(y),start+19*SR)
            local=[replace(e,t=e.t-a/SR) for e in notes
                   if a/SR-.4<e.t+max((e.duration,*e.string_hold)) and e.t<b/SR+.3]
            if not local:
                if b==len(y):break
                continue
            diff=perform(y[a:b],local,profile,seed+start)-y[a:b]
            if a:
                ramp=min(2*SR,len(diff))
                diff[:ramp]*=np.linspace(0.,1.,ramp)
            if b<len(y):diff[-2*SR:]*=np.linspace(1.,0.,2*SR)
            out[a:b]+=diff
            if b==len(y):break
        return out
    rng=np.random.default_rng([int(seed),827502])
    low=change_rate(y,SR,r.RATE)
    real=r.analysis(low)
    db=r.reference(real)
    predicted=r.estimate(notes,len(real),profile.family,stamp,r.weights())
    bins=budget(real-db,predicted,notes,profile,rng)
    add=synthesize(bins,len(low),rng)
    part=change_rate(add,r.RATE,SR)[:len(y)]*np.float32(10**(.05*db))
    return y+part
