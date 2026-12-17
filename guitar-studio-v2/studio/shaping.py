"""Estimate and transfer time-dependent pickup and damping characteristics.

The reference holds the robust average of normalized sub-band energies at
a few fixed ages. There is no waveform, phase, onset sequence or duration
list in this representation. The output keeps the performed string phases.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import fft,ndimage
from .imprint import harmonics,cross_section,PARTIALS

AGE=np.array([.011,.030,.054,.084,.124,.182,.263,.368,.515,.714,1.04])
EDGE=np.array([30,124,185,271,388,554,775,1088,1520,2100,2940,4050,5575,7790,11300])
CENTER=np.sqrt(EDGE[:-1]*EDGE[1:])
B=len(CENTER)
N=1536
H=288

@dataclass(frozen=True)
class Envelope:
    # (average level, spectral shape on the same relative scale, effective count)
    groups:tuple=()
    def get(self,poly):
        return next((a for a in self.groups if a[0]==int(poly)),None)

def measure(frames,at,notes,sr):
    power=frames.real**2+frames.imag**2
    bins=np.rint(EDGE*frames.shape[1]*2/sr).astype(int)
    band=np.add.reduceat(power,bins,axis=1)[:,:-1]
    return summaries(band,at,notes)

def times(notes):
    return np.asarray([g.t for g in notes]),np.asarray([g.duration for g in notes])

def summaries(band,at,notes):
    if not notes:return Envelope()
    t,d=times(notes)
    ix=np.searchsorted(t,at,side='right')-1
    j=ix.clip(0,len(t)-1)
    age=at-t[j]
    available=(ix>=0)&(age<np.minimum(1.15,d[j]))&(band.sum(1)>1.e-10)
    group=np.asarray([int(len(g.notes)>=3) for g in notes])
    lev=10*np.log10(np.maximum(band.sum(1),1.e-12))
    center=np.zeros(len(t))
    for i in range(len(t)):
        sel=lev[(ix==i)&(age>=.022)&(age<min(.083,d[i]+.008))]
        if len(sel):center[i]=np.percentile(sel,61)
        else:center[i]=np.nan
    available&=np.isfinite(center[j])
    db=lev-center[j]
    profile=np.clip(10.*np.log10(band/np.maximum(1.e-10,band.sum(1,keepdims=True))+1.e-8),-72.,0.)
    groups=[]
    index=np.searchsorted((AGE[1:]+AGE[:-1])*.5,age)
    for kind in (0,1):
        use=available&(group[j]==kind)
        if not use.any():continue
        rows=[]
        for k in range(len(AGE)):
            ok=use&(index==k)
            if np.any(ok):
                count=len(np.unique(j[ok]))
                volume=float(np.median(db[ok]))
                level=np.median(profile[ok],axis=0)
                rows.append((int(k),round(volume,3),tuple(map(float,np.round(level,2))),count))
        groups.append((kind,tuple(rows),int((group==kind).sum())))
    return Envelope(tuple(groups))

@lru_cache(5)
def window(n):
    return np.sqrt(np.hanning(n+1)[:-1]).astype('f')

def capture(audio,sr,notes):
    # During long improvisations adapt to the most recent playing.
    if not len(notes):return Envelope()
    keep=notes[-42:]
    start=max(0,round((keep[0].t-.06)*sr))
    y=audio[start:]
    n=round(sr*N/48000)
    hop=round(sr*H/48000)
    if len(y)>sr*22:
        start=len(audio)-sr*22;y=audio[start:]
    x=np.pad(y,(n//2,n//2))
    z=np.lib.stride_tricks.sliding_window_view(x,n)[::hop]
    frames=fft.rfft(z*window(n),axis=-1)
    at=(np.arange(len(frames))*hop+start)/sr
    return measure(frames,at,keep,sr)

def difference(want,played,match):
    # Separate spectral transfer from overall loudness. A higher-register
    # answer naturally has less energy at the bottom of the recording.
    before={k:(level,z,n) for k,level,z,n in want[1]}
    after={k:(level,z,n) for k,level,z,n in played[1]}
    indices=sorted(set(before)&set(after))
    if len(indices)<2:return np.zeros((len(AGE),B),'f')
    parts=[];mass=[]
    for k in indices:
        level,x,n=before[k]
        measured,y,m=after[k]
        x=np.asarray(x);y=np.asarray(y)
        diff=ndimage.gaussian_filter1d(x-y,.68,mode='nearest')
        evidence=np.clip((y+58.)/22.,.12,1.)
        volume=np.clip(level-measured,-10.5,5.)
        # Keep average spectral gain neutral; adjust only the relative
        # level between attack and body. A long held ending is protected.
        weight=10**(y/10.)
        diff-=np.average(diff,weights=weight)
        diff=evidence*np.clip(diff,-8.5,8.)
        parts.append(diff);mass.append(volume)
    parts=np.array(parts)
    base=np.mean(parts[:min(len(indices),5)],0,keepdims=True)
    amount=.69 if match else .33
    response=amount*(parts-.53*base)
    vol=np.asarray(mass)*np.interp(AGE[indices],[0.,.13,.32,.73,1.05],[.68,.79,.66,.35,.24])
    response+=vol[:,None]*(1. if match else .83)
    response=ndimage.gaussian_filter1d(response,.55,axis=0,mode='nearest')
    out=np.stack([np.interp(AGE,AGE[indices],col) for col in response.T],1)
    if indices[-1]<len(AGE)-1:
        out[indices[-1]:]*=np.linspace(1.,.47,len(AGE)-indices[-1])[:,None]
    return np.clip(out,-11.,7.).astype('f')

@lru_cache(16)
def basis(sr):
    freq=fft.rfftfreq(N,1./sr)
    phi=np.stack([np.interp(freq,CENTER,v) for v in np.eye(B)])
    phi[:,freq>8400]*=np.clip((12100.-freq[freq>8400])/3700.,0.,1.)
    return phi.astype('f')

def play(y,sr,events,profile):
    guide=profile.envelope
    if not guide.groups or not events:return y
    if profile.selection not in ('auto','locked',profile.family):return y
    # Weighted overlap-add; centered windows maintain sample-exact alignment.
    pad=N//2
    x=np.pad(y,(pad,pad+H))
    frames=np.lib.stride_tricks.sliding_window_view(x,N)[::H]*window(N)
    ticks=np.arange(len(frames))*H/sr
    z=fft.rfft(frames,axis=1)
    measured=measure(z,ticks,events,sr)
    grid=np.zeros((len(ticks),B),'f')
    t,d=times(events)
    ix=np.clip(np.searchsorted(t,ticks,side='right')-1,0,len(events)-1)
    age=np.maximum(0.,ticks-t[ix])
    kind=np.array([len(g.notes)>=3 for g in events])
    for p in (0,1):
        group=measured.get(p)
        reference=guide.get(p) or guide.get(1-p)
        if not group or not reference:continue
        wanted=difference(reference,group,reference[0]==p)
        mask=kind[ix]==p
        for n in range(B):
            grid[mask,n]=np.interp(age[mask],AGE,wanted[:,n])
    grid*=np.clip(1.-(age-d[ix]-.033)/.105,0.,1.)[:,None]
    grid=ndimage.gaussian_filter1d(grid,1.04,axis=0,mode='nearest')
    db=grid@basis(sr)
    # Correct remaining pickup resonances at the ACTUALLY played pitch.
    # No extrapolation of this correction into chords, scrapes or bends.
    stamp=profile.imprint
    freqs=fft.rfftfreq(N,1./sr)
    if stamp.notes and profile.drive<.4:
        for i,g in enumerate(events):
            if len(g.notes)!=1 or g.duration<.115 or g.pitch_paths or g.articulation=='palm-mute':continue
            p=g.notes[0]
            target,evidence=cross_section(stamp.notes,p)
            if not evidence:continue
            real=harmonics(y[round((g.t+.024)*sr):round((g.t+g.duration)*sr)],p,sr)
            if real is None:continue
            f=440*2**((p-69.)/12)*PARTIALS
            high=f<6500.
            delta=np.clip(target-real,-12.,np.clip(19.+.36*real,2.4,10.))
            delta=ndimage.gaussian_filter1d(delta,.39,mode='nearest')
            delta*=np.clip((5300.-f)/2150.,0.,1.)
            correction=np.interp(freqs,np.r_[0.,f[high],7000.],np.r_[0.,delta[high],0.])
            active=ix==i
            tilt=np.interp(age[active],[0.,.026,.061,g.duration,g.duration+.045],[.14,.50,.86,.86,0.])
            db[active]+=evidence*tilt[:,None]*correction[None,:]
    db*=np.clip(1.-.62*profile.drive,.44,1.)
    z*=np.exp(np.clip(db,-13.,9.)*np.float32(np.log(10.)/20.))
    waves=fft.irfft(z,N,axis=-1)*window(N)
    out=np.zeros_like(x)
    denom=np.zeros_like(x)
    norm=window(N)**2
    for j,frame in enumerate(waves):
        a=j*H
        out[a:a+N]+=frame
        denom[a:a+N]+=norm
    out=out[pad:pad+len(y)]/np.maximum(.01,denom[pad:pad+len(y)])
    return out.astype('f')
