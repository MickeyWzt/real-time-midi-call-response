"""Phrase boundary policy on an absolute, sample-based performance clock.

A planned instant is provisional until it reaches the audio callback. The
player can extend a phrase at any point, including while a reply is rendering.
"""
from __future__ import annotations
from dataclasses import dataclass
from .timefeel import next_entry
from .ensemble_time import place
from .patience import anticipate,TAUS
import numpy as np

PACING=('natural','patient','quick','manual')

@dataclass(frozen=True)
class Handoff:
    requested:float
    guard:float
    last:float
    release:float
    style:str
    bound:float
    predicted:tuple
    reason:str
    file_detail:object=None
    def describe(self):
        return dict(policy=self.style,entry=round(self.requested,5),protect_until=round(self.guard,5),
            last_attack=round(self.last,5),estimated_release=round(self.release,5),
            model_ioi={str(q):round(x,4) for q,x in zip(TAUS,self.predicted)},
            predicted_wait=round(self.bound,4),reason=self.reason,
            **({'file_motion':vars(self.file_detail)} if self.file_detail is not None else {}))

def protection(events,feel,style,predicted):
    last=events[-1]
    chords=np.mean([len(g.strings)>2 for g in events[-10:]])
    gaps=np.diff([e.t for e in events[-12:]])
    q50,q75,q875,q925,q96,q98=predicted
    count=len(events)
    # Uncertainty increases the room for a breath. A stable rhythm allows a
    # shorter interval without chopping off offbeats or syncopated entries.
    fast=style=='quick'
    careful=style=='patient'
    quantile=(q98 if careful else (.46*q875+.54*q925 if fast else
              (q96 if chords>=.47 else .76*q925+.24*q96)))
    if count<3:
        quantile=max(quantile,.97 if count==1 else .90)
    center=float(np.median(gaps)) if len(gaps) else .54
    width=min(.22,feel.spread*1.7+(1.-feel.reliable)*.106)
    breath=np.clip(.295+.44*center+width,.39,.86)
    if careful:breath+=.19
    if fast:breath*=.75
    # A player who repeatedly leaves the same large gap in a figure should
    # not be interrupted within it even when the last few notes are fast.
    large=gaps[gaps>=max(.20,center*1.19)]
    allowance=0.
    if len(large)>=2:
        q=float(np.percentile(large,67))
        peers=np.sum(abs(large-q)<max(.071,q*.143))
        if peers>=2:allowance=min(q+width,1.46)
    cap=np.clip(max(1.12,1.56*feel.local,1.58*center),1.12,2.04)
    if len(gaps)>=3 and len(gaps)<7:
        # A short phrase with a clear clock should not wait an extra
        # empty beat just because its training cohort contained slow songs.
        typical=float(np.percentile(gaps,85))
        cap=min(cap,max(.95,typical*1.56+.068,1.36*feel.local))
    if careful:cap+=.39
    if fast:cap*=.85
    protect=max(float(breath),min(float(cap),max(float(quantile),allowance)))
    lead=.112 if careful else .043 if fast else .075
    return last.t+protect+lead,quantile

def known_end(events,intent,now,release,style,guard):
    """An imported take is closed. The mic can still receive a new attack.

    Do not transfer the shorter offline clock to a live performance. At a
    known boundary an incomplete rest can end on the next heard stroke.
    """
    f=intent.feel
    if len(events)<5 or style=='patient' or f.kind in ('free','unmetered'):return guard,None
    hand=getattr(intent,'cycle',None)
    if hand and hand.confidence>=.68:
        # A closed take cannot be interrupted. But an audible stroke at
        # the edit must still have at least one inter-attack duration.
        last=events[-1]
        if (hand.lock or len(events)>=8) and any(p.voice!='brush' for p in hand.places):
            near,i=min((abs((last.t-hand.origin-p.offset+.5*hand.period)%hand.period-.5*hand.period),j)
                     for j,p in enumerate(hand.places) if p.voice!='brush')
            if near<.095:
                earliest=max(now,last.t+.71*hand.advance(i),release+.012)
                return float(min(guard,earliest)),None
    if f.reliable<.57 or abs(f.motion)>.04 or intent.strummed or len(events)<8:return guard,None
    t=np.array([g.t for g in events[-24:]])
    gaps=np.diff(t)
    if len(t)<6 or t[-1]-t[0]<f.local*2.95:return guard,None
    # Prefer an actually observed spacing of the player's main accents.
    # A pair of fast passing notes cannot set that spacing on its own.
    candidates=[]
    for gap in gaps:
        if gap<max(.22,.41*f.local) or gap>1.28*f.local:continue
        close=abs(gaps-gap)<np.clip(.105*gap,.026,.065)
        if close.sum()<max(4.,.27*len(gaps)):continue
        unit=float(np.median(gaps[close]))
        phase=np.rint((t-t[-1])/unit)
        error=t-t[-1]-phase*unit
        main=abs(error)<min(.068,unit*.172)
        if main.sum()<max(5.,.41*len(t)) or not main[-4:-1].any():continue
        proposed=t[-1]+unit+.48*np.median(error[main])
        if proposed<max(now,release+.077)-.009 or proposed>guard+.018:continue
        # A proper breath when a line ends on an exceptionally short note.
        if proposed-t[-1]<min(.325,.81*float(np.median(gaps))):continue
        candidates.append((-int(close.sum()),-int(main.sum()),max(now,proposed,release+.077)))
    if not candidates:return guard,None
    at=float(min(candidates)[2])
    return min(guard,at),at

def decide(events,intent,elapsed,style='natural',*,ready=0.,manual=False,heard_until=None,
           completed=False,source=None):
    if style not in PACING:raise ValueError('未知的接句时间设置。')
    f=intent.feel
    now=max(float(elapsed),float(ready))
    last=events[-1]
    release=last.t+last.duration
    if heard_until is not None:release=max(release,float(heard_until))
    p=anticipate(events)
    quick=style=='quick'
    if manual or style=='manual':
        return Handoff(now,now,last.t,release,'manual',0.,p,'cue')
    if intent.support:
        start=next_entry(f,now,protect=last.t+f.local*.42)
        start=place(events,f,start,max(now,last.t+f.local*.42))
        return Handoff(start,now,last.t,release,style,0.,p,'accompany')
    guard,amount=protection(events,f,style,p)
    # Do not subtract silence twice. A natural pause already recorded in
    # the take counts toward the guard, as does time spent rendering.
    # A last sustained chord may fade through the relative detection floor
    # well before the player releases it. Leave room for the hand to lift.
    extra=.116 if quick else .354 if style=='patient' else (
        .286 if last.duration>.52 or len(events)<3 else .188)
    guard=max(float(guard),float(release+extra))
    cycle=getattr(intent,'cycle',None)
    file_start=False
    if completed:
        shorter,entry=known_end(events,intent,now,release,style,guard)
        if entry is not None:
            return Handoff(entry,shorter,last.t,float(release),style,float(amount),p,'file-accent')
        file_start=shorter<guard-.0001
        guard=shorter
    if cycle is not None:
        t,slot=cycle.entrance(max(guard,now))
        return Handoff(float(t),guard,last.t,float(release),style,float(amount),p,
                     'file-cycle' if file_start else 'hand-cycle')
    if f.reliable>=.39:
        t=next_entry(f,now,protect=guard)
        t=place(events,f,t,max(now,guard))
        reason='pulse'
        from .inflection import anchored
        corrected=False
        if not intent.strummed:
            t,corrected=anchored(events,f,t,max(now,guard))
            if corrected:reason='accent-phase'
        if not corrected and t-max(now,guard)>.62 and f.local>.70 and f.density<=.56:
            # Fast movement inside a slower pulse: an intact subdivision
            # can be the pickup, without a gratuitous extra slow beat.
            alt=t-.5*f.local
            if alt>=max(now,guard):t=alt;reason='subdivision'
    else:
        t=max(now,guard)
        reason='free'
    if completed and source is not None and style in ('natural','quick'):
        from . import file_clock
        entry=file_clock.observe(events,intent,elapsed,release,style,source)
        if entry is not None:
            revised=max(now,float(elapsed)+file_clock.select(t-elapsed,entry))
            if abs(revised-t)>.001:
                floor=min(revised,max(now,float(elapsed)+entry.minimum))
                return Handoff(revised,floor,last.t,float(release),style,float(amount),p,
                               'file-'+entry.source,entry)
    result=Handoff(float(t),guard,last.t,float(release),style,float(amount),p,reason)
    lock=getattr(intent,'entrance',None)
    return lock.rearm(result,now) if lock else result
