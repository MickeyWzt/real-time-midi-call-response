"""Interpretable, quantized 10 ms observations for same-gesture listening checks.

No audio or token sequence from an evaluation target enters the reply renderer.
Integers are measured quantities with units, not opaque IDs whose numeric order
can be confused with musical distance. The clock always follows the recording.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import fft
from . import flight
from .features import mono,change_rate

HZ=24000
HOP=240
SIZE=1200
PITCH_MISSING=-1
PARTS=12
SCHEMA={'hop_ms':10,'window_ms':50,'fields':['pitch_10cent','relative_dB_x2','above_2k_dB',
    'attack_flux','periodicity_percent']+['partial_%d_dB'%i for i in range(1,PARTS+1)],
    'missing_pitch':PITCH_MISSING,'missing_partial':-90}

@dataclass(frozen=True)
class Tokens:
    ids:np.ndarray

    @property
    def time(self):return np.arange(len(self.ids))*.01
    @property
    def pitch(self):return np.where(self.ids[:,0]>=0,self.ids[:,0]/10.,np.nan)
    @property
    def level(self):return self.ids[:,1]/2.
    @property
    def high(self):return self.ids[:,2].astype(float)
    @property
    def harmonics(self):return np.where(self.ids[:,5:]==-90,np.nan,self.ids[:,5:].astype(float))

    def public(self):
        return dict(**SCHEMA,frames=self.ids.tolist())


def encode(y,sr):
    x=change_rate(mono(y),sr,HZ)
    if len(x)<SIZE//2 or len(x)>HZ*12:raise ValueError('对照需要 0.025 到 12 秒的声音。')
    if not np.isfinite(x).all():raise ValueError('录音含无效采样。')
    curve=flight.trace(change_rate(x,HZ,flight.R))
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,SIZE//2),SIZE)[::HOP]
    t=np.minimum(len(curve.pitch)-1,np.arange(len(frames))*2)
    z=abs(fft.rfft(frames*np.hanning(SIZE).astype('f'),2048,axis=1))
    energy=z*z
    total=energy.sum(1).clip(1.e-12)
    db=10*np.log10(total/max(1.e-10,np.percentile(total,90.)))
    db=np.where(total<1.e-8,-60.,db)
    high=10*np.log10((energy[:,171:].sum(1)/total).clip(1.e-7))
    flux=np.linalg.norm(np.maximum(0.,np.diff(z,axis=0,prepend=z[:1])),axis=1)
    flux/=np.sqrt(total.clip(max(1.e-9,np.percentile(total,90.)*.003)))
    p=curve.pitch[t]
    clear=(curve.clarity[t]>.72)&(db>-32.)&(total>1.e-8)
    hz=440*2**((p-69)/12.)
    centers=hz[:,None]*np.arange(1,PARTS+1)
    loc=np.rint(centers*(2048/HZ)).astype(int)
    width=np.maximum(2,np.minimum(np.rint(loc*.016),np.floor(hz[:,None]*.28*2048/HZ))).astype(int)
    offsets=np.arange(-16,17)
    ix=np.clip(loc[:,:,None]+offsets,1,z.shape[1]-1)
    amp=np.max(z[np.arange(len(z))[:,None,None],ix]*(abs(offsets)<=width[:,:,None]),2)
    harm=20*np.log10((amp/np.sqrt(total[:,None])).clip(1.e-4))
    harm=np.where(clear[:,None]&(centers<10500),harm,-90)
    ids=np.c_[np.where(clear,p*10,-1),np.clip(2*db,-120,48),high,100*flux.clip(0,1),100*curve.clarity[t],harm]
    return Tokens(np.rint(ids).astype(np.int16))


def mean(x):
    x=x[np.isfinite(x)]
    return round(float(np.mean(x)),3) if len(x) else None


def distance(a,b,notes):
    """Compare like with like. Silence, missing pitch and one-sided tails are reported separately."""
    n=min(len(a.ids),len(b.ids))
    time=a.time[:n]
    def window(start,end,multi=False):
        inside=(time>=start)&(time<end)
        active=inside&(a.level[:n]>-32.)
        pitch=active&np.isfinite(a.pitch[:n])&np.isfinite(b.pitch[:n])&(not multi)
        same=pitch&(abs(a.pitch[:n]-b.pitch[:n])<2.)
        partial=a.harmonics[:n][same]
        diff=abs(partial-b.harmonics[:n][same])
        use=(partial>-48)&np.isfinite(diff)
        h=abs(a.high[:n]-b.high[:n])
        level=abs(a.level[:n]-b.level[:n])
        cents=abs(a.pitch[:n]-b.pitch[:n])*100
        return dict(start=round(float(start),4),end=round(float(end),4),
            common=int(pitch.sum()),frames=int(inside.sum()),pitch_cents=mean(cents[pitch]),level_db=mean(level[inside]),
            missing=int(np.sum(active&np.isfinite(a.pitch[:n])&~np.isfinite(b.pitch[:n]))) if not multi else None,
            high_db=mean(h[active]),partial_db=mean(diff[use]),flux=mean(abs(a.ids[:n,3]-b.ids[:n,3])[active]))
    rows=[dict(note=g.label,**window(g.t,notes[i+1].t if i+1<len(notes) else n*.01,g.multi))
          for i,g in enumerate(notes) if g.t<n*.01]
    # Polyphonic frames have no trustworthy single-fundamental interpretation.
    summary=window(0,n*.01,any(g.multi for g in notes))
    summary.update(extra_ms=(len(b.ids)-n)*10,short_ms=(len(a.ids)-n)*10)
    return dict(summary=summary,notes=rows)
