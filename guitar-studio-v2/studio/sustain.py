"""Energy carried from the pick into each course and back into the body.

All damping is local to a physical string. The next contact sets the
limit of that vibration. The bridge and neighbouring courses may still
ring. Sample, tuning, picking schedule and the score remain unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import ndimage,signal
from . import material
from .instrument import SR
from .strings import TUNING

@dataclass(frozen=True)
class Response:
    projection:float=1.
    direct:float=.9
    yielding:float=1.
    finish:float=1.
    align:bool=True
    common:float=1.
    learned:float=.0
    resonance:float=.0

NATURAL=Response()
STRINGS=Response(1.21,1.,1.04,.88,True,.86,.78,.0)

@lru_cache(652)
def anchor(lib,key):
    x=material.excitation(lib,key)[:int(SR*.48)].astype('d')
    # The sample has a pick noise before the working length of the
    # string is released. Keep ~3 ms of that contact, not a leading gap.
    step=SR//1000
    a=x[:len(x)//step*step]
    if len(a)<.078*SR:return 0,0.,0.
    w=np.mean(a.reshape(-1,step)**2,1)
    p=ndimage.uniform_filter1d(w,5,mode='nearest').clip(1.e-12)
    first=p[:74]
    i=max(0,min(32,int(np.argmax(first>=.041*max(first)))-2))
    # Distinguish fast transients from a bright, long-lived sustain.
    q=np.maximum(1.e-12,ndimage.uniform_filter1d(w,24,mode='nearest'))
    top=float(np.percentile(q[i:i+64],81))
    centre=float(np.median(q[i+82:i+156])) if len(q)>i+98 else top
    last=float(np.median(q[i+274:i+382])) if len(q)>i+304 else centre*.54
    return int(i*step),min(11.,max(-1.,10.*np.log10(top/centre))),min(24.,max(-1.,10.*np.log10(top/last)))

def sounding(h,g,score,settings):
    # Keep the remaining voices of a grip ringing under a partial brush.
    # A wrong-fret overlap on the same string is never allowed.
    end=h.hold/SR
    same=0.
    later=score.gestures[h.index+1:h.index+4]
    start=h.sample/SR
    last=not later
    gap=later[0].t-start if later else 0.
    if later and gap>0.:
        following=later[0]
        a=dict(g.strings);b=dict(following.strings)
        held=sum(1 for s,p in a.items() if b.get(s)==p)
        if b.get(h.s)==h.p:same=.67
        if h.s not in b and held and g.multi and h.s<min(b):same=1.
        if h.p==TUNING[h.s] and h.s not in b:same=max(.8,same)
        if following.articulation in ('hammer','pull-off','slide') and h.s in b:
            same=.0
            end=max(end,gap)
        if h.technique not in ('palm-mute','dead') and g.multi and gap<.65 and g.duration>.092:
            # Do not add sounded attacks or fill a clear rest. Only the
            # common pressure still held in the fretting hand is eligible.
            allowed=min(end+.18,max(end,min(gap*.89,.56)))
            if same>.9 and end>=.28:allowed=max(allowed,min(.59,gap+.12))
            high=1. if h.s<3 else .55
            end+=(allowed-end)*min(1.,settings.common*same*high)
    if h.next_contact:end=min(end,h.next_contact/SR)
    return max(.00002,end),same,last

def pick(y,h,g,base,settings):
    early,late=base
    linked=h.technique in ('slide','hammer','pull-off')
    if linked or h.technique in ('palm-mute','dead'):return
    grip=1. if g.multi else .45
    peak=np.clip(.52+.46*g.gain,.45,1.32)
    # A pluck has a fast bending component and slower transverse modes.
    # The received sample already has its own losses, avoid double decay.
    need=np.clip((9.4+1.8*grip-.36*h.s)-late,-1.2,10.8)
    fast=np.clip(4.7+.75*grip-.8*early,0.,8.)
    fast=min(fast,max(.6,need*.82+.9))*settings.projection
    slow=np.clip(need-fast,-2.,6.8)*settings.direct
    t=np.maximum(np.arange(len(y),dtype='f')/SR-.009,0.)
    db=fast*(np.exp(-t/(.069+.005*h.s))-.33)+slow*(np.exp(-t/.32)-.655)*1.59
    db*=peak*(.74+.26*grip)
    y*=np.exp(np.float32(.11512925)*db.clip(-10.,6.6))

def damp(y,h,g,end,same,last,settings):
    if not len(y):return
    mute=h.technique in ('palm-mute','dead')
    open_=(h.p==TUNING[h.s])
    connected=h.next_contact>0 and h.next_contact/SR-end<.016
    if last and not mute:
        # A final held chord decays on its own. The last articulated event
        # need not have its resonance cut at the notated duration.
        end+=settings.finish*(.44 if g.multi else .32)
    if connected:
        start=max(.0,end-min(.041,.33*end))
        a=min(len(y),round(start*SR))
        w=np.linspace(0.,1.,len(y)-a,dtype='f')
        if len(w):y[a:]*=(1.-.52*w)*np.cos(.5*np.pi*w**2)
    else:
        # Gradual fret pressure and the bridge response have different
        # time scales. Retain ringing beneath the hand as it lifts.
        damp=min(.123,.040+.27*end)
        if mute:damp*=.32
        if last and not mute:damp=.187
        start=max(.016,end-damp)
        a=max(0,round(start*SR))
        z=y[a:]
        if len(z):
            carry=(1.+.46*same+.18*open_)*(1.12-.044*h.s)
            tau=(.030 if mute else .076 if g.multi else .096)*settings.yielding*carry
            if last and not mute:tau*=2.42
            blink=.41 if mute else .73
            # Continuous loss and first derivative, even on a short note.
            t=np.arange(len(z),dtype='f')/SR
            d=np.maximum(0.,t-.77*damp*(1.-np.exp(-t/max(.004,damp*.77))))
            f=d/max(.008,tau)
            env=blink*np.exp(-f*1.52)+(1.-blink)*np.exp(-f*.54)
            cutoff=signal.lfilter([.32],[1.,-.68],z).astype('f')
            dark=.76*(1.-np.exp(-f*.63))
            z[:]=env*(z+dark*(cutoff-z))
    n=min(len(y),round(SR*(.004 if connected else .056)))
    if n:y[-n:]*=np.cos(np.linspace(0.,np.pi*.5,n,dtype='f'))**2

def free(y,h,g,energy,same,last,end,settings):
    from .string_hold import AGE
    # Match the dynamic span of the *whole* decay, not a per-frame
    # automatic gain. Never raise the noise floor to make up for silence.
    step=round(.004*SR)
    n=len(y)//step
    if n<8:return False
    state=np.mean(y[:n*step].reshape(-1,step).astype('d')**2,1)
    state=ndimage.uniform_filter1d(state,6,mode='nearest').clip(1.e-10)
    reference=np.percentile(state[:min(n,16)],83.)
    amplitude=10.*np.log10(state/max(1.e-9,reference))
    a=np.arange(n,dtype='f')*.004+.002
    energy,limit=energy
    # Where the grip allows common tones to ring, retain them through a
    # partial brush. A change of fretting position damps the old grip.
    release=min(limit,end)
    t=h.hold/SR
    legato=h.technique in ('slide','pull-off','hammer')
    if last:
        release=t+settings.finish*(.45 if g.multi else .34)
    u=a*min(1.35,max(.31,t/max(.035,release)))
    physical=np.interp(u,AGE,energy,left=0.)
    physical=np.minimum(physical,44.)
    impact=(1.-np.exp(-np.maximum(a-.012,.0)/.094))
    early=(.52 if not g.multi else 1.)*(.75+.25*g.gain)
    # The body radiates the brief initial displacement more efficiently
    # than the transverse mode measured by the pickup.
    radiated=(5.9*settings.projection*early if not legato else .7)*impact
    observed=ndimage.gaussian_filter1d(amplitude,5.,mode='nearest')
    if last:
        physical=np.minimum(physical,3.2+15.*a+14.*np.maximum(0.,a-.74))
    end_time=np.maximum(.0,a-release)
    lower=5.7*impact+9.*a
    maximum=3.+105.*a
    floor=(8.+38.*a+57.*end_time)*settings.direct
    predicted=np.maximum(physical+radiated,lower+23.*end_time)
    predicted=np.minimum(predicted,np.minimum(maximum,floor))
    predicted=np.maximum(predicted,(a-release-.066)*61.)
    if limit<=.85 and not last:predicted=np.maximum(predicted,(a-limit+.025)*116.)
    correction=ndimage.gaussian_filter1d((-predicted-observed).clip(-64.,1.92),3.8)
    correction=np.minimum.accumulate(correction-.27*np.exp(-a/.09))
    natural=np.maximum(0.,a-release+.06)
    conventional=-((2.85+1.35*early)*impact+natural*61./settings.yielding)
    db=(settings.learned*correction+(1.-settings.learned)*conventional)
    db+=np.clip(-.52*10.*np.log10(reference+.0001),-4.,4.)+2.6
    if legato:db-=1.7
    y*=np.exp(np.float32(.11512925)*np.interp(np.arange(len(y))/SR,a,db).astype('f'))
    next_hit=h.next_contact and h.next_contact<=len(y)+6
    k=min(len(y),round(SR*(.009 if next_hit else .047)))
    if k:y[-k:]*=np.cos(np.linspace(0.,np.pi*.5,k,dtype='f'))**2
    return True

def play(h,g,key,lib,guitar,score,energy=None):
    from .resident import pitch,voice
    settings=guitar.sustain
    raw=material.excitation(lib,key)
    linked=h.technique in ('slide','hammer','pull-off')
    mute=h.technique in ('dead','palm-mute')
    pos,early,late=anchor(lib,key)
    start=round(.032*SR) if linked else (pos if settings.align else 0)
    end,same,last=sounding(h,g,score,settings)
    until=end+(.19 if mute else .63 if not last else 1.6*settings.finish+.23)
    samples=round(until*SR)
    if h.next_contact:samples=min(samples,h.next_contact)
    y=pitch(raw,samples,h.motion,start,2.**((h.p-key[1])/12.))
    if not len(y):return y
    n=min(len(y),round((.007 if linked else .00108)*SR))
    y[:n]*=np.sin(np.linspace(0.,np.pi*.5,n,dtype='f'))**2
    if linked:y*=.84
    if mute:
        tau=.039 if h.technique=='dead' else .088
        y*=np.exp(-np.arange(len(y),dtype='f')/(SR*tau))
    if h.technique in ('harmonic','pinch-harmonic'):
        limit=min(.46*SR,440.*2.**((h.p-69)/12)*2.23)
        y=signal.sosfilt(signal.butter(2,limit,fs=SR,output='sos'),y).astype('f')
    if guitar.gradients:y=voice(y,h,g,guitar)
    if energy is None or mute or not free(y,h,g,energy,same,last,end,settings):
        pick(y,h,g,(early,late),settings)
        damp(y,h,g,end,same,last,settings)
    accent=1.044 if len(g.strings)>1 and h.s==g.strings[-1][0] else 1.
    power=h.gain*(1.11 if h.direction is not None else 1.)
    return y*float(max(1.e-8,power)**1.06*accent)
