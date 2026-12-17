"""Realize a changing harmonic field from the call and learned transition counts."""
from __future__ import annotations
from functools import lru_cache
from dataclasses import dataclass
from math import log
import numpy as np
from .strings import TUNING,INTERVALS,shapes,NAMES
from .language import QUAL
from .instrument import ROOT

@dataclass(frozen=True)
class Harmony:
    root:int
    quality:str
    notes:tuple
    @property
    def name(self):return NAMES[self.root]+self.quality

@lru_cache(1)
def harmony_model():
    with np.load(ROOT/'models/harmony.npz',allow_pickle=False) as h:
        return {k:h[k] for k in h.files}
@lru_cache(1)
def by_chord():
    from .grips import standard
    return standard()

def chord(root,q):
    return Harmony(int(root),q,tuple((int(root)+i)%12 for i in INTERVALS[q]))

def field(intent,duration,style,step,context,rng):
    """Compare possible progressions; no score, loop or stored song is consulted."""
    k=intent.key.tonic
    minor=int(intent.key.minor)
    p=harmony_model()
    heard=intent.harmonic_run
    seen=[(g.root,g.quality) for g in heard]
    # Estimate harmonic rate in pulses and avoid changing chords for ornaments.
    intervals=np.diff([g.t for g in heard])/intent.pulse
    intervals=intervals[intervals>.82]
    width=float(np.clip(np.median(intervals),1.6,5.)) if len(intervals) else (3.6 if style=='chords' else 3.)
    steps=int(np.clip(round(duration/width),1,6))
    if duration>=3.25 and intent.pressure<.57 and style=='chords':steps=max(2,steps)
    if intent.role=='echo-space' and duration<2.9:steps=1
    if intent.support:
        if seen:return [chord(*seen[-1])]
        steps=1
    if not intent.strummed and style=='line' and intent.role not in ('develop','invite'):
        steps=min(2,steps)
    pool=by_chord()
    popular=set(q for r,q in seen)
    roots=[(r-k)%12 for r,q in seen]
    if context.last and not intent.changed and len(roots)<2:
        prior=[(g.root-k)%12 for g in context.last.user if g.root>=0]
        roots=prior[-2:]+roots
    if not roots:roots=[0]
    want_close=intent.role not in ('invite','develop') or intent.pressure>.36 or step%5!=1
    candidates=[]
    for (r,q) in pool:
        a=chord(r,q)
        quality=QUAL.index(q)
        pc=(r-k)%12
        weight=[intent.key.weights[n] for n in a.notes]
        out_of_key=sum(max(0.,.81-x) for x in weight)
        observed=(r,q) in seen
        # A real dominant or borrowed chord remains legal even under key uncertainty.
        evidence=1.7*intent.key.profile[r]+.60*(q in popular)+1.12*observed
        evidence+=.48*log(p['q'][minor,pc,quality]+.035)
        evidence-=3.2*out_of_key
        evidence-=.31*max(0,len(weight)-3)
        if r==k:
            main='m' if minor else ''
            evidence+=1.22*(q==main)-.82*(q==('' if minor else 'm'))
        if q=='5':evidence+=.99*(q in popular)-1.03
        if q in ('sus2','sus4','add9'):evidence+=.43+.44*intent.ringing
        if not observed and min(weight)<.1 and not (q in ('','7') and pc==7):evidence-=2.25
        if intent.support and not seen:evidence+=4.8*(r==k)
        candidates.append((a,pc,evidence))
    beam=[(0.,[],roots)]
    for i in range(steps):
        final=i==steps-1
        options=[]
        # Limited exploration among near alternatives. Every harmony traverses
        # the same voice, mode, repetition, and cadence costs.
        perturb=rng.gumbel(size=(len(beam),len(candidates)))
        for j,(score,path,hist) in enumerate(beam):
            prev=hist[-1]
            cond=p['p2'][minor,hist[-2],prev] if len(hist)>1 else p['p'][minor,prev]
            for h,(a,r,val) in enumerate(candidates):
                transition=.85*log(cond[r]+.023)
                if r==prev:
                    transition=-1.76 if not path else -3.75
                    if path and a==path[-1]:continue
                if final:
                    transition+=.41*log(p['end'][minor,r]+.043)
                    transition+=(4.75 if want_close else -.75)*(r==0)
                    if want_close and r==0:transition+=2.51*(a.quality==('m' if minor else ''))
                    if want_close and a.quality.startswith('sus'):transition-=1.86
                    if want_close and prev==7 and r==0:transition+=.69
                    if not want_close:transition+=.72*(r!=0 and min(intent.key.weights[n] for n in a.notes)>.65)
                elif steps>1 and r==0 and prev==0:transition-=2.1
                if i==0 and a.root==k and len(heard)>1 and heard[-1].root==k and steps>1:transition-=2.3
                if path:
                    shared=len(set(a.notes)&set(path[-1].notes))
                    transition+=.24*shared-.34*(a in path)
                if context.last and not i and context.last.response:
                    prior=context.last.response[0]
                    transition-=.79*(a.root==prior.root and a.quality==prior.quality)
                explore=(.40 if intent.role=='develop' else .28)*min(3.,perturb[j,h])
                options.append((score+val+transition+explore,path+[a],hist+[r]))
        beam=sorted(options,key=lambda o:-o[0])[:5]
    has_near=sum(1 for s,path,hist in beam if s>beam[0][0]-1.26)
    return beam[min(has_near-1,int(rng.choice([0,0,0,1,2])))][1]

def choose_grip(harmony,previous,position,style,desired,history,count):
    """Cost over positions and actual frets, with open strings and shared fingers."""
    options=by_chord()[harmony.root,harmony.quality]
    before=dict(previous) if previous else {}
    def price(shape):
        pos=shape.pos
        matches=sum(1 for s,n in shape.strings if before.get(s)==n)
        distance=sum(min(7,abs(before[s]-n)) for s,n in shape.strings if s in before)
        top=shape.notes[-1]
        return (.54*abs(pos-position)+.32*pos+.23*abs(top-desired)
                 +.63*abs(len(shape.notes)-count)+.14*distance-.48*matches
                 +.52*(shape.strings in history)-.21*(shape.notes[0]%12==harmony.root))
    return min(options,key=price)
