"""Sub-band stochastic detail of a performance, in physical time.

Separate the spectral valleys from the tonal peaks of a vibrating string.
No short-time spectrum or audio snippet from an input is stored. The timbre
condition consists of percentiles from a different gesture or passage.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import fft,ndimage
from scipy.special import expit
from .strings import TUNING

RATE=24000
N=960
H=240
FPS=100
EDGES=np.array([75,325,625,1000,1500,2175,3125,4475,6400,8750,11600])
FREQ=np.sqrt(EDGES[:-1]*EDGES[1:])
BANDS=len(FREQ)
BINS=np.rint(EDGES*N/RATE).astype(int)
WINDOW=np.hanning(N+1)[:-1].astype('f')
MODEL='residue_1'
DILATIONS=(1,1,3,5,9,13)
TARGET=1+2*BANDS

def analysis(x):
    """One level and two ten-band spectra per 10 ms.
    The valley statistic approximates diffuse power conservatively. It is
    not a separation ground truth, especially on distorted chords.
    """
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,N//2),N)[::H]
    out=[]
    for a in range(0,len(frames),1280):
        z=fft.rfft(frames[a:a+1280]*WINDOW,axis=1)
        power=(z.real*z.real+z.imag*z.imag)*(2./(N*np.sum(WINDOW**2)))
        band=np.add.reduceat(power,BINS,axis=1)[:,:-1]
        total=band.sum(1)
        # A lower quantile avoids putting narrow tonal energy back as hiss.
        values=[]
        for l,r in zip(BINS,BINS[1:]):
            k=int(np.floor((r-l)*.24))
            q=np.partition(power[:,l:r],k,axis=1)[:,k]
            values.append(q*float((r-l)/.36))
        residual=np.minimum(band,np.stack(values,1))
        out.append(np.column_stack([total,band,residual]))
    return 10.*np.log10(np.concatenate(out).clip(1.e-16))

def reference(curves):
    z=curves[:,0]
    return float(np.percentile(z,91))

def characterize(normalized):
    db=normalized[:,0]
    selected=(db>-24.)
    if not selected.any():selected[:]=True
    content=normalized[selected,1:]-db[selected,None]
    a,b=np.percentile(content,[50,83],axis=0)
    q=np.percentile(np.clip(db,-63.,12.),[5,18,61,84,99])
    return np.concatenate([(a+44.)*.045,(b-a-8.)*.09,(q+13.)*.069]).clip(-3.5,3.5).astype('f')

@dataclass(frozen=True)
class Surface:
    descriptor:tuple=()
    calls:int=0
    def describe(self):return dict(control_bands=BANDS,observed=int(self.calls))

def inspect(x,sr,events):
    if not events or len(x)<sr*.11:return Surface()
    from .features import change_rate
    # A new setting replaces old evidence after a few seconds of playing.
    a=max(0.,events[-1].t-9.5,events[0].t-.074)
    b=min(len(x)/sr,events[-1].t+events[-1].duration+.16)
    if b-a<.08:return Surface()
    y=change_rate(x[round(a*sr):round(b*sr)],sr,RATE)
    measured=analysis(y)
    ref=reference(measured)
    if ref<-77:return Surface()
    return Surface(tuple(map(float,characterize(measured-ref))),int(sum(g.t>=a for g in events)))

def switches(events,length,family):
    time=np.arange(length,dtype='f')/FPS
    at=np.asarray([g.t for g in events],'f')
    hold=np.asarray([max((g.duration,*g.string_hold)) for g in events],'f')
    gain=np.asarray([g.gain for g in events],'f')
    width=np.asarray([len(g.notes) for g in events],'f')
    top=np.asarray([max(g.notes) for g in events],'f')
    bottom=np.asarray([min(g.notes) for g in events],'f')
    fret=np.asarray([min([p-TUNING[s] for s,p in g.strings if p>TUNING[s]] or [0]) for g in events],'f')
    side=np.asarray([g.strings[0][0] for g in events],'f')
    motion=np.asarray([g.articulation in ('slide','slide-like','bend','bend-like','vibrato-like','vibrato') for g in events],'f')
    legato=np.asarray([g.articulation in ('hammer','pull-off','slide-like','slide') for g in events],'f')
    up=np.asarray([0 if g.up is None else (1 if g.up else -1) for g in events],'f')
    spread=np.asarray([g.spread for g in events],'f')
    ix=np.searchsorted(at,time,side='right')-1
    follow=(ix+1).clip(0,len(at)-1)
    j=ix.clip(0,len(at)-1)
    prev=np.maximum(0,j-1)
    age=time-at[j]
    off=time-at[j]-hold[j]
    has_next=(ix+1<len(at))
    lead=np.where(has_next,at[follow]-time,2.)
    length_to_next=np.where(has_next,at[follow]-at[j],hold[j]+.29)
    dt=np.diff(at,prepend=-1.)
    alive=(off<=.0)&(age>=.0)
    jump=np.where(has_next,fret[follow]-fret[j],.0)
    gap=np.maximum(.0,length_to_next-hold[j])
    def spike(z,scale):return np.exp(-.5*(z/scale)**2)
    a=np.maximum(0.,age)
    # Release information and the approaching fret are known when rendering
    # the composed phrase. These features cannot enter the onset detector.
    values=np.column_stack([np.clip(np.log1p(a*25.)-1.56,-2.,2.),
      spike(age,.012),spike(age,.036),spike(age,.092),spike(age,.22),
      np.exp(-a*2.6),alive,age<0,off>.0,np.clip(off*5.,-1.5,1.5),
      spike(off,.022),spike(off,.058),spike(off,.135),spike(lead,.018),
      spike(lead,.055),spike(lead,.13),np.minimum(1.,lead*3),
      np.clip(gap*5.,0.,2.),np.minimum(2.,dt[j]*3.),np.minimum(2.,hold[j]*2.4),
      np.log(gain[j].clip(.1))*1.9,np.minimum(2.,gain[follow]),gain[prev],
      (width[j]-2.)*.48,width[j]>2,width[j]==1,(top[j]-62.)*.0625,(bottom[j]-52.)*.0625,
      (top[j]-bottom[j])*.0625,(fret[j]-5.)*.145,(side[j]-2.5)*.4,up[j],spread[j]*23.,
      motion[j],legato[j],legato[follow],(width[follow]-2.)*.45,up[follow],
      jump.clip(-8.,8.)*.16,np.abs(jump).clip(0.,9.)*.16,
      np.abs(top[follow]-top[j]).clip(.0,15.)*.075,at[j]*0.+(family=='steel'),
      at[j]*0.+(family=='electric'),at[j]*0.+(family=='nylon')])
    return values.astype('f')

@lru_cache(2)
def weights(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as f:
        return dict(f)

def logits(x,style,w):
    a=x@w['xm']+np.asarray(style,'f')@w['sm']+w['bias']
    for i,d in enumerate(DILATIONS):
        z=a*expit(a)
        z=np.pad(z,((d,d),(0,0)))
        u=np.concatenate((z[:-2*d],z[d:-d],z[2*d:]),1)
        a=a+.62*(u@w[f'w{i}']+w[f'b{i}'])
    return ((a*expit(a))@w['final']+w['last']).reshape(len(x),-1,TARGET)

def estimate(events,n,family,style,w):
    x=switches(events,n,family)
    v=logits(x,style.descriptor,w)
    return v*w['scale']+w['base']
