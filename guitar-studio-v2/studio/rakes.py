"""Repeated strokes across damped strings, including the empty return.

Keep damped strokes separate from ringing chords. Record only support,
direction, envelope duration and broad spectral colour, never source audio.
"""
from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import numpy as np
from scipy import signal,fft,ndimage
from .instrument import bank,SR
from .features import mono,change_rate
from . import repair

EDGES=np.array([70.,155.,300.,560.,1000.,1800.,3100.,5300.])
def broad(y,sr):
    m=min(len(y),round(.082*sr))
    n=fft.next_fast_len(m)
    z=abs(fft.rfft(y[:m]*np.hanning(m).astype('f'),n))**2
    indices=np.clip(np.rint(EDGES*n/sr).astype(int),0,len(z)-1)
    e=np.add.reduceat(z,indices)[:-1]
    return 10.*np.log10((e+1.e-10)/max(1.e-9,float(e.sum())))

def detect(c,x,sr):
    if c.thumb or not c.places:return c
    seeded=any(p.voice=='brush' for p in c.places)
    if not seeded:
        if (c.confidence<.57 or len(c.places)<3 or c.repeated<4 or
            np.mean([p.connected for p in c.places])>.70):return c
    # Look around known damped beats for a measured run of hand movement.
    # Spectral flux includes a string physically brushed but never fretted.
    base=max(0.,c.origin-.4)
    rate=12000
    y=change_rate(mono(x[round(base*sr):]),sr,rate)
    if len(y)<rate:return c
    win=324
    z=np.lib.stride_tricks.sliding_window_view(np.pad(y,win//2),win)[::60]
    spec=abs(fft.rfft(z*np.hanning(win).astype('f'),axis=-1))
    flux=np.linalg.norm(np.maximum(.0,spec[2:]-spec[:-2]),axis=1)
    peak=np.r_[0.,0.,flux]
    energy=np.linalg.norm(spec[:,2:],axis=1)
    ref=float(np.percentile(energy,97))
    if ref<.001:return c
    indices=signal.find_peaks(peak,height=.043*ref,distance=16)[0]
    audible=[p for p in c.places if p.voice!='brush']
    quiet=[p for p in c.places if p.voice=='brush']
    delta=lambda u,v:(u-v+.5*c.period)%c.period-.5*c.period
    guesses=[]
    for k in indices:
        if k<7 or k+10>=len(energy):continue
        time=base+k*.005-.008
        phase=time-c.origin
        d=min((abs(delta(phase,p.offset)) for p in quiet),default=0.)
        if d>.344:continue
        closest=min(audible,key=lambda p:abs(delta(phase,p.offset)))
        gap=delta(phase,closest.offset)
        if -.087<gap<max(.111,min(.247,.74*min(closest.low,closest.high))):continue
        strength=max(energy[k-1:k+7])/ref
        floor=float(np.percentile(energy[k-13:k-3],32)) if k>=13 else ref
        if not .046<strength<.573 or peak[k]/ref<.235*strength:continue
        if max(energy[k-1:k+7])<1.43*floor:continue
        if not seeded:
            # Require an actual silencing of the previous note and a
            # fresh attack. Modulation of a vibrating string is not a tap.
            prev=min(audible,key=lambda p:(phase-p.offset)%c.period)
            lag=(phase-prev.offset)%c.period
            if floor>.145*ref or lag<.137 or prev.slide:continue
            if lag<.93*min(prev.high,prev.low) or peak[k]/ref<.33*strength:continue
        segment=y[(k-2)*60:(k+15)*60]
        low=energy[k+6:k+16]
        tone=float(np.clip(np.median(low)/(strength*ref),.06,.89))
        guesses.append((phase,strength,tone,broad(segment,rate)))
    if len(guesses)<2:return c
    out=list(audible);done=[]
    for phase,power,timbre,color in sorted(guesses,key=lambda r:-r[1]):
        p=min(quiet or audible,key=lambda h:abs(delta(phase,h.offset)))
        d=(p.offset+delta(phase,p.offset)) if seeded else phase%c.period
        if any(abs(delta(d,q))<.082 for q in done):continue
        parts=[v for v in guesses if abs(delta(d,v[0]))<.049]
        at=d+np.mean([delta(v[0],d) for v in parts])
        observed=len({round((v[0]-at)/c.period) for v in parts})
        if observed<2 and (not seeded or abs(delta(d,p.offset))>.064):continue
        if not seeded:
            opportunities=sum(.02 < c.origin+at+k*c.period < len(x)/sr-.054 for k in
                    range(-1,2+int((len(x)/sr-c.origin)/c.period)))
            if observed<.53*opportunities or np.median([v[2] for v in parts])>.73:continue
        if any(abs(delta(at,q.offset))<.088 for q in audible):continue
        power=float(np.median([v[1] for v in parts]))
        value=float(np.median([v[2] for v in parts]))
        stamp=tuple(map(float,np.median([v[3] for v in parts],axis=0)))
        done.append(float(at))
        spread=float(np.std([v[1] for v in parts])/max(.06,power))
        out.append(replace(p,offset=float(at),gain=power,high=.098,low=.089,voice='brush',
              repeats=observed,certainty=min(.94,.38*observed+.2),rub=stamp,dull=value,variation=spread,
              slide=0,arrival=0.,connected=0.,attack=(),sustain=None,strokes=()))
    if not seeded:
        return replace(c,returns=tuple(sorted(out[len(audible):],key=lambda p:p.offset)))
    for p in quiet:
        if all(abs(delta(p.offset,q))>=.078 for q in done):out.append(p)
    return replace(c,places=tuple(sorted(out,key=lambda p:p.offset)))

@lru_cache(40)
def keys(electric,s):
    lib=bank('touch' if electric else 'soundboard')
    return tuple(k for k in lib.info if k[0]==s and (k[2]==2 if electric else 6<=k[2]<=8))

def play(event,hit,profile,length,rng):
    """A short sequence of actual string excitations, with an early left
    hand stop. A body knock would have a different attack and no traversal.
    """
    from .imprint import min_phase
    electric=profile.family=='electric'
    lib=bank('touch' if electric else 'soundboard')
    order=list(event.strings)
    if hit.up:order.reverse()
    y=np.zeros(length,'f')
    speed=float(np.clip(event.spread/max(len(order)-1,1),.0047,.010))
    for j,(s,p) in enumerate(order[:5]):
        pool=keys(electric,s)
        if not pool:continue
        key=min(pool,key=lambda v:abs(v[1]-p)+rng.uniform(0.,1.34))
        x=repair.read(lib,key)
        i=round(SR*speed*(j+rng.uniform(.0,.34)))
        n=min(length-i,len(x))
        if n<64:continue
        clock=np.arange(n,dtype='f')/SR
        weight=rng.uniform(.85,1.17)/(1.+.084*j)
        stop=.027+.069*hit.tone
        y[i:i+n]+=weight*x[:n]*np.exp(-clock/stop)
    if hit.color and np.max(abs(y),initial=0.)>.012:
        diff=np.clip(np.asarray(hit.color)-broad(y,SR),-12.,9.)
        z=ndimage.gaussian_filter1d(diff,.48)
        center=np.sqrt(EDGES[1:]*EDGES[:-1])
        taps=min_phase(np.r_[0.,center,7700.],np.r_[0.,z*.82,min(.0,z[-1])],SR,n=1024,support=432)
        y=signal.fftconvolve(y,taps)[:length]
    n=min(round(.023*SR),length)
    y[-n:]*=np.linspace(1.,0.,n)
    return y
