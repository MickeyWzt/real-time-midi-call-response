"""Physical controls for the 07 study. No recorded audio in a control vector.

Each pluck inherits the timing, string, pitch, attack and samples from 06.
A small bank of smooth overtone gains is applied only to that vibrating
string. Its transient, sustained portion and damping have distinct controls.
The live predictor consumes the current motion and the player's own past.
"""
from __future__ import annotations
from functools import lru_cache
from collections import deque
from math import exp,log
from pathlib import Path
import numpy as np
from scipy import fft
from fy.instrument import OPEN,SR
from fy.paths import MODELS
from duo_lab.tech.nylon import frequency
from .neck import ScoreStrings
from duo_lab.tech.touch import Finger,NOISE,LINK

MODEL=MODELS/'response07.npz'
RATIO=np.array([.30,1.,2.,3.,4.,5.,6.5,9.,12.,16.5,23.,33.,49.,74.,110.])
B=len(RATIO)
REGIONS=((.0,.014),(.014,.064),(.064,.117),(.12,.202),(.210,.318),(.330,.490),(.510,.710),(.724,1.05))
TIMES=np.array([.0065,.039,.089,.158,.259,.399,.591,.87])
N=len(REGIONS)
A=N+2
SIZE=A+2*B
ALLOWED=('pick','roll','up','down','vibrato','bend','staccato','tremolo','fan')+LINK

def path(m,past):
    """Condition on the score and known physical context, never on mic samples."""
    p=m.pitch
    s=m.string
    fret=p-OPEN[s]
    h=m.hold
    prev=past[-1] if past and m.time-past[-1].time<1.7 else None
    before=past[-2] if len(past)>1 and prev and m.time-past[-2].time<2.1 else None
    jump=p-prev.pitch if prev else 0
    step=prev.pitch-before.pitch if before else 0
    gap=m.time-prev.time if prev else 1.72
    change=abs(prev.string-s) if prev else 1
    last=prev.hold if prev else .2
    same=int(bool(prev and s==prev.string))
    high=(p-62)/12.
    dyn=np.clip(log(m.velocity/.46),-.55,.45)
    g=[
        high,high**2,(fret-5)/6,(fret/10)**2,fret==0,fret<=2,fret>=8,
        min(1.2,h),log(h+.06),h<.13,h<.22,h<.36,h>.64,
        dyn,dyn*high,dyn*(fret<3),m.kind=='hammer',m.kind=='pull',m.kind=='slide',
        m.kind in LINK,m.kind=='vibrato',float(m.take),float(abs(m.take)),
        jump==0 and bool(prev),abs(jump)>=5,jump>0,jump<0,jump*step<0,jump*step>0,
        min(7,abs(jump)),min(6,abs(step)),prev is None,change,same,change>1,
        gap<.19,gap<.3,gap>.5,gap>.85,gap<.05,log(gap+.06),
        min(1.,last),min(1.,last)-min(1.,h),gap-last<.045,abs(gap-last)<.068,
        gap-last>.21,(gap-last<.05)*same,abs(jump)*same,
        min(1.,h)*high,min(1.,h)*same,min(1.,h)*(abs(jump)>3),
        sum(m.time-x.time<.68 for x in past),
        sum(m.time-x.time<1.48 for x in past)]
    # The same pitch on a wound and an unwound string can be very different.
    g.extend(i==s for i in range(6))
    g.extend((i==s)*min(fret,13)/8 for i in range(6))
    g.extend((i==s)*min(h,.68) for i in range(6))
    g.extend(i==fret for i in range(14))
    g.extend(i==p for i in range(40,81))
    g.extend(i==s*14+fret and fret<=13 for i in range(84))
    return np.asarray(g,float)


def inputs(notes):
    past=deque(maxlen=7)
    result=[]
    for m in notes:
        result.append(path(m,past))
        past.append(m)
    return np.stack(result)


def limits(params):
    # Set independent, physically conservative limits on the controllers.
    out=np.asarray(params).copy()
    out[...,1]=np.clip(out[...,1],-10.,8.5)
    for j in (0,*range(2,A)):
        out[...,j]=np.clip(out[...,j],-10.,7.5)
    out[...,A:]=np.clip(out[...,A:],-16.,23.)
    return out


@lru_cache(maxsize=48)
def freqs(length):
    return fft.rfftfreq(length,1./SR)


def tone(y,p,db,ringing=False):
    n=fft.next_fast_len(len(y)+1024,real=True)
    sp=fft.rfft(y,n)
    hz=freqs(n)
    f=frequency(p)
    vals=np.interp(hz,f*RATIO,db)
    vals*=np.interp(hz,[0.,62.,9300.,14800.,21300.],[.24,1.,.93,.38,0.])
    gain=np.exp(vals*(np.log(10.)/20.))
    if ringing:
        # During sustain, reinforce actual partials, not the room noise in
        # the sample. A broad tolerance preserves modest pitch drift.
        order=np.maximum(1.,np.rint(hz/f))
        delta=np.abs(hz-f*order)
        radius=np.minimum(.34*f,15.+hz*.011)
        mask=1./(1.+(delta/radius)**4)
        ceiling=np.interp(hz,[0.,1100.,3200.,7000.,15000.],[6.,6.,4.,2.2,1.])
        gain=mask*np.minimum(gain,ceiling)+(1.-mask)*np.minimum(gain,.29)
    sp*=gain.astype('f')
    return fft.irfft(sp,n)[:len(y)]


def power(x):
    return float(np.mean(np.square(x)))+1.e-12


def voice_shape(y,m,ctrl):
    """Operate on an available guitar note before it enters the string mixer."""
    if len(y)<900 or m.kind not in ALLOWED or not np.any(ctrl):return y
    base=y
    # Keep the pitch motion of slides and bends intelligible.
    soften=.72 if m.kind in ('slide','bend','tap') else 1.
    n=min(len(y),10560)
    onset=tone(base[:n],m.pitch,ctrl[A:A+B]*soften)
    if len(y)>5200 and m.hold>.076:
        sustain=tone(base,m.pitch,ctrl[A+B:]*soften,ringing=m.hold>.24 and m.kind not in ('bend','slide'))
        i=min(n,round(.055*SR))
        j=min(n,round(.156*SR))
        cross=np.sin(np.linspace(0,np.pi/2,j-i))**2
        sustain[:i]=onset[:i]
        sustain[i:j]=sustain[i:j]*cross+onset[i:j]*(1.-cross)
        if len(y)>14000:
            # Never lift the high-frequency floor of an expiring string
            # indefinitely. Keep the captured decay under the learned tip.
            t=np.arange(len(sustain)-j)/SR
            gain=np.interp(t,[0.,.15,.36,.59],[1.,.92,.53,.17])
            sustain[j:]=gain*sustain[j:]+(1.-gain)*base[j:]
        v=sustain
    else:
        v=onset
    # A change in tone should not accidentally become a new accent.
    a,b=672,min(len(y),3072)
    ratio=np.clip(np.sqrt(power(base[a:b])/power(v[a:b])),.37,2.20)
    v*=ratio
    v[:72]*=np.sin(np.linspace(0.,np.pi/2,72))**2
    v[-96:]*=np.cos(np.linspace(0.,np.pi/2,96))**2
    # The other level controls are relative to the settled attack, in dB.
    anchor=ctrl[1]
    points=[0.]
    levels=[ctrl[0]+anchor]
    for j,t in enumerate(TIMES[1:],1):
        if j>1 and t>=m.hold+.005:break
        points.append(t)
        levels.append(anchor+(ctrl[j] if j!=1 else 0.))
    begin=max(m.hold-.019,points[-1]+.002)
    points.extend((begin,begin+.028,begin+.104))
    levels.extend((levels[-1],levels[-1]+ctrl[N],levels[-1]+ctrl[N+1]))
    gain=10.**(np.clip(levels,-17.,10.)*.05)
    v*=np.interp(np.arange(len(y)),np.multiply(points,SR),gain)
    return v.astype('f',copy=False)


class Response:
    def __init__(self,file=MODEL):
        with np.load(file,allow_pickle=False) as data:
            self.mu=data['mu']
            self.sd=data['sd']
            self.w=data['weight']
            self.b=data['bias']
        if self.w.shape!=(len(self.mu),SIZE) or not np.isfinite(self.w).all():
            raise ValueError('invalid response')
    def predict(self,x):
        return limits(np.clip((x-self.mu)/self.sd,-4.5,4.5)@self.w+self.b)


class StudyStrings(ScoreStrings):
    def __init__(self,controllers,seed=7):
        super().__init__(seed=seed)
        self.rows=iter(controllers)
    def render(self,m,rr=0,prev=None):
        v=super().render(m,rr,prev)
        return voice_shape(v,m,next(self.rows))
