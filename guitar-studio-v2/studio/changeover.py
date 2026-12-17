"""Infer which part of a recurring stroke pattern carries a harmony change.

A pressed chord may be lifted early on just the last stroke of a group.
Pooling that action into every upstroke erases both the choke and the long
responses elsewhere. Keep the two observations on separate timescales.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
import numpy as np
from scipy import ndimage
from .features import mono
from .strings import TUNING

@dataclass(frozen=True)
class Change:
    t:float
    phase:int
    weight:float
    span:float
    lifted:float=0.
    depth:float=0.
    def describe(self):
        return dict(t=round(self.t,4),phase=self.phase,weight=round(self.weight,3),
               prior_seconds=round(self.span,4),damping_at=round(self.lifted,4),
               reduction_db=round(self.depth,2))

def levels(x,sr):
    hop=round(.005*sr)
    y=mono(x)
    if len(y)<hop*3:return np.zeros(0),sr/hop
    power=np.mean(y[:len(y)//hop*hop].reshape(-1,hop).astype('d')**2,1)
    level=10.*np.log10(ndimage.uniform_filter1d(power,5,mode='nearest').clip(1.e-12))
    return level,sr/hop

def lift(envelope,rate,on,off):
    """Abrupt, sustained drop behind a stable string attack. Avoid a
    detector which guesses a muted hand from a low-level late tail alone.
    """
    begin=max(0,round(on*rate));finish=min(len(envelope),round((off-.016)*rate))
    a=envelope[begin:finish]
    if len(a)<32:return .0,.0
    r=np.arange(max(16,len(a)-round(.42*rate)),len(a)-8)
    if not len(r):return .0,.0
    peak=np.percentile(a[3:min(len(a),26)],76)
    if peak<-75.:return .0,.0
    def around(low,high):
        return np.median(a[(r[:,None]+np.arange(low,high)).clip(0,len(a)-1)],axis=1)
    early=around(-14,-2);late=around(3,15)
    depth=early-late
    sustain=around(5,22)
    score=.68*depth+.32*(early-sustain)-.35*np.maximum(.0,peak-early-10.)
    allowed=(peak-sustain>8.1)&(depth>4.95)&(early-sustain>5.0)
    if not allowed.any():return .0,.0
    k=int(np.argmax(np.where(allowed,score,-100.)))
    if score[k]<5.38:return .0,.0
    hand=int(r[k])
    # A later full re-attack is not evidence of silent hand travel.
    if np.mean(a[hand+3:]>early[k]-3.9)>.36:return .0,.0
    return float(hand/rate),float(np.clip(depth[k],5.5,25.))

def continuity(cycle,events,energy,rate,marks):
    # A repeated unbroken stroke carries stronger sustain evidence than
    # the last truncated sound in a window or a switch to a new grip.
    # Keep the right hand moving through the brief dip in a beating chord.
    groups=[[] for q in cycle.places]
    for a,b in zip(events,events[1:]):
        if (not a.multi or not b.multi or a.up is None or b.up is None or
             any(abs(b.t-q.t)<.071 for q in marks)):continue
        span=b.t-a.t
        if span<.206 or span>1.48:continue
        if a.root>=0 and b.root>=0 and (a.root,a.quality)!=(b.root,b.quality):continue
        error,i=min((abs((a.t-cycle.origin-v.offset+.5*cycle.period)%cycle.period-.5*cycle.period),k)
                     for k,v in enumerate(cycle.places))
        if error>.081 or abs(cycle.advance(i)-span)>.105:continue
        p=cycle.places[i]
        if p.voice!='both' or p.width<.46 or p.slide or p.rub:continue
        level=energy[max(0,round(a.t*rate)):round((b.t-.025)*rate)]
        if len(level)<26:continue
        peak=float(np.percentile(level[3:min(len(level),26)],74))
        if peak<-74.:continue
        tail=level[-max(11,round(len(level)*.19)):]
        fall=peak-float(np.percentile(tail,48))
        onset,depth=lift(energy,rate,a.t,b.t)
        # A large sudden drop is a deliberate mute even in a live room.
        if onset or fall>16. or peak-np.percentile(tail,20)>20.:groups[i].append(None)
        else:groups[i].append(fall)
    updated=list(cycle.places)
    for i,stats in enumerate(groups):
        alive=[v for v in stats if v is not None]
        if not alive or len(alive)/len(stats)<.5:continue
        p=updated[i]
        if p.connected<.24 and len(alive)<2 and not marks:continue
        d=cycle.advance(i)
        if max(p.high,p.low)<.51*d and len(alive)<2:continue
        updated[i]=replace(p,low=max(p.low,d*.991),high=max(p.high,d*.991),
                         connected=max(.82,p.connected),sustain=float(np.median(alive)))
    return replace(cycle,places=tuple(updated))

def observe(cycle,events,run,x,sr):
    if cycle.thumb or len(events)<4:return cycle
    energy,rate=levels(x,sr)
    marks=[]
    for n,h in enumerate(run[1:],1):
        if h.root<0 or h.t-run[n-1].t<.47:continue
        matches=[(j,g) for j,g in enumerate(events) if j and abs(g.t-h.t)<.155 and g.multi]
        if not matches:continue
        j,g=min(matches,key=lambda v:abs(v[1].t-h.t)+.054*(v[1].root!=h.root))
        prior=events[j-1]
        span=g.t-prior.t
        if span<.123 or span>2.19 or (span>1.63 and not cycle.lock):continue
        if not prior.multi or (prior.root>=0 and g.root==prior.root and g.quality==prior.quality):continue
        error,i=min((abs((g.t-cycle.origin-v.offset+.5*cycle.period)%cycle.period-.5*cycle.period),k)
                      for k,v in enumerate(cycle.places) if v.voice!='brush')
        if error>.112:continue
        trust=float(np.exp(-.5*(error/.068)**2)*cycle.confidence)
        if g.root!=h.root:trust*=.59
        if prior.root!=run[n-1].root:trust*=.79
        if trust<.37:continue
        early,depth=lift(energy,rate,prior.t,g.t)
        marks.append(Change(g.t,i,trust,span,early,depth))
    cycle=continuity(cycle,events,energy,rate,marks)
    return replace(cycle,changes=tuple(marks))

def phase_value(cycle,i,elapsed,pace):
    if not cycle.changes:return .0
    same=[p for p in cycle.changes if p.phase==i]
    if not same:return .0
    support=sum(p.weight for p in same)/max(1.,sum(p.weight for p in cycle.changes))
    # A change on a held-down weak beat is still a harmonic landmark.
    # Predict its recurrence on the *input* clock including any pickup.
    anchor=cycle.due if cycle.due>=0. else cycle.origin+cycle.places[cycle.entry].offset
    error=min(abs((elapsed+anchor-p.t+pace*.5)%pace-pace*.5) for p in same)
    width=np.clip(.105*pace,.135,.38)
    return support*(.77+1.25*float(np.exp(-.5*(error/width)**2)))

def perform(notes,spec,cycle):
    lifted=[m for m in cycle.changes if m.lifted>.058]
    if not lifted:return notes
    played=list(notes)
    for j in range(1,len(notes)):
        goal=spec[j];prior=spec[j-1]
        if not goal.entry or prior.place.slide or prior.following+.027<prior.duration:continue
        g=played[j-1];after=played[j]
        if not g.multi or g.up is None or after.root<0 or g.root<0:continue
        if (g.root,g.quality)==(after.root,after.quality):continue
        span=after.t-g.t
        eligible=[m for m in lifted if m.phase==goal.phase and .65*m.span<=span<=1.52*m.span]
        if not eligible:continue
        mark=max(eligible,key=lambda m:m.weight-.56*abs(m.span-span))
        if mark.weight<.50:continue
        travel=mark.span-mark.lifted
        stop=.65*(span-travel)+.35*span*mark.lifted/mark.span
        if not .068<stop<span-.045 or stop<g.spread+.037:continue
        # A free string responds to the heel of the hand later than the
        # fretted notes. Keep a short residual vibration on both.
        release=[]
        for n,(s,p) in enumerate(g.strings):
            end=stop+(.012 if p==TUNING[s] else -.002)+.008*(s/5.-.5)
            end=min(span-.017,max(g.offsets[n]+.042,end))
            release.append(float(end))
        played[j-1]=replace(g,duration=max(release),string_hold=tuple(release),
                    fret_lift=(float(mark.depth),float(span)))
        # Damp any unstruck low strings which are still ringing through
        # the penultimate movement on the same grip.
        for prior_index in range(max(0,j-4),j-1):
            q=played[prior_index]
            if not q.string_hold or q.t+max(q.string_hold)<g.t+stop:continue
            end=g.t+stop-q.t
            held=tuple(min(end,u) for u in q.string_hold)
            played[prior_index]=replace(q,duration=max(held),string_hold=held)
    return played
