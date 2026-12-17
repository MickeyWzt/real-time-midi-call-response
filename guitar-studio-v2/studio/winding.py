"""Steel-string handling noise from contact travel, with no audio library.

Pakarinen, Penttinen & Bank (2007) motivate the separation of slide-speed
dependent winding noise and the string's longitudinal resonances. This
is a compact perceptual implementation, not their experimental apparatus.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import signal
from .instrument import SR
from .strings import TUNING

@dataclass(frozen=True)
class Move:
    time:float
    duration:float
    travel:float
    source:int
    peak:float
    index:int
    def public(self):
        return dict(at=round(self.time,4),span=round(self.duration,4),string=int(6-self.source),
                  distance_mm=round(self.travel*1000.,2),level=round(self.peak,4),next=self.index)

def width(fret):
    return .643*2.**(-fret/12.)

def neck(g):
    return {s:p-TUNING[s] for s,p in g.strings if p>TUNING[s]}

def choose(score):
    notes=score.gestures
    slots=score.search.get('change_slots',())
    positions=score.search.get('left_hand',())
    poses={}
    for j,idx in enumerate(slots):
        if j<len(positions):
            poses[idx]={s:p for s,p in enumerate(positions[j]) if p}
    last=-1.
    result=[]
    for i in range(1,len(notes)):
        left,right=notes[i-1:i+1]
        if right.t-last<.38 or left.contacts or left.articulation in ('hammer','pull-off'):continue
        if slots and i not in slots:continue
        if not slots and not (left.multi and right.multi):continue
        if i in poses and slots.index(i):
            j=slots[slots.index(i)-1]
            a,b=poses[j],poses[i]
        else:
            j=i-1
            a,b=neck(left),neck(right)
        if not a or not b or a==b:continue
        # Estimate the shift of the stopped bass side. An open string,
        # chord inversion or right hand changing range need not displace
        # the fretting hand at all.
        floor_a=min(a.values());floor_b=min(b.values())
        if not slots and abs(floor_b-floor_a)<2:continue
        moves=[]
        for s in (0,1,2,3):
            if s not in a:continue
            target=b.get(s,floor_b)
            shift=target-a[s]
            if not shift:continue
            shift=float(np.clip(shift,-8,8))
            distance=width(a[s])-width(a[s]+shift)
            likelihood=(1. if s in b else .58)*(.74 if s==3 else 1.)
            if abs(floor_a-floor_b)<1:likelihood*=.47
            moves.append((abs(distance)*likelihood,s,distance,likelihood))
        if not moves:continue
        metric,s,travel,certainty=max(moves)
        if metric<.011:continue
        # Start on release, never make a pre-echo of a future attack.
        origin=left.t
        limit=right.t-.013
        lifted=max(g.t+end for g in notes[j:i]
             for (q,p),end in zip(g.strings,g.string_hold or (g.duration,)*len(g.strings))
             if q==s or g==left)
        start=max(origin+.037,min(lifted-.012,limit-.047))
        free=limit-start
        if free<.039:continue
        duration=min(free,.139,.046+1.08*abs(travel))
        release=np.clip((limit-lifted+.058)/.127,.27,1.)
        grab=np.clip(abs(travel)/.046,.51,1.19)*certainty**.63
        power=(.49*min(1.36,left.gain)+.51*min(1.36,right.gain))
        amplitude=power*(.088+.057*release)*grab
        if amplitude<.021:continue
        result.append(Move(float(start),float(duration),float(travel),s,float(amplitude),i))
        last=right.t
    return result

def band(x,low,high):
    sos=signal.butter(2,[low,high],btype='bandpass',fs=SR,output='sos')
    y=signal.sosfilt(sos,x)
    return y/(1.e-6+np.std(y))

def friction(work,rng):
    n=round(work.duration*SR)
    if n<60:return np.zeros(max(0,n),'f')
    t=np.arange(n)/max(1,n-1)
    # A finger travelling along wound wire excites successive ridges.
    # Transverse lift varies over the move and breaks periodic contact.
    skew=.66 if work.travel<0. else .44
    skew+=rng.uniform(-.12,.12)
    u=np.where(t<skew,t/skew,(1.-t)/(1.-skew))
    speed=np.sin(.5*np.pi*u)**1.32
    turbulence=np.interp(t,np.linspace(.0,1.,17),rng.normal(1.,.055,17))
    speed*=turbulence
    pitch=(.000335,.000276,.000217,.000173)[work.source]
    scale=abs(work.travel)/(pitch*work.duration)
    avg=np.clip(scale,.074e3,2.47e3)
    rate=(avg/max(.1,speed.mean()))*speed
    rumble=rng.standard_normal(n)
    jitter=.078*band(rumble,86,510)
    roughness=.035*band(rumble,1680,5480)
    hz=(rate*(1.+jitter+roughness)).clip(0.,4230.)
    phase=np.cumsum(hz)*2.*np.pi/SR
    tooth=np.sin(phase)+.32*np.cos(2*phase+.7)+.18*np.sin(3*phase)
    # Strong friction lasts for part of the transit. Follow the first
    # skin fold with a later contact at a different tangent speed.
    seed=rng.uniform(.32,.54)
    ridge=np.exp(-.5*((t-seed)/.138)**2)+.66*np.exp(-.5*((t-seed-.28)/.073)**2)
    env=speed*(.13+.87*ridge)
    pulse=rng.normal(0,1,n)
    lift=band(pulse,760.,5900.)
    carrier=band((.46*tooth+.71*lift)*env,680.,6720.)
    center=[1460.,1870.,2260.,2660.][work.source]*rng.uniform(.91,1.14)
    z=signal.lfilter(*signal.iirpeak(center,14.,fs=SR),pulse)
    z/=max(.0001,np.std(z))
    residual=band(pulse,355.,2580.)
    y=carrier*.33+(.32*residual+.46*z)*env+.11*band(pulse,3200.,9100.)*speed
    y*=np.sin(np.pi*t)**.42
    y/=max(.001,float(np.std(y)))
    return y.astype('f')

def perform(tracks,score,level=1.):
    candidates=choose(score)
    if not candidates:return []
    rng=np.random.default_rng([int(score.seed),int(score.intent.turn),71233])
    energy=np.std(tracks.sum(0).reshape(-1))
    # Silent input and silent gestures must remain silent. Cap the
    # handling signal relative to the simultaneous acoustic response.
    gain=min(2.12,energy*1.43)
    played=[]
    for move in candidates:
        x=friction(move,rng)
        a=round(move.time*SR);n=min(len(x),tracks.shape[1]-a)
        if n<293 or a<0:continue
        tracks[move.source,a:a+n]+=x[:n]*(level*gain*move.peak)
        played.append(move.public())
    return played
