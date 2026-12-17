"""Infer a held left-hand position and plan new, playable chord moves."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from collections import Counter
import numpy as np
from scipy.special import log_softmax
from . import position,fretting
from .strings import TUNING
from .harmony import chord

def skipped(v):
    return len(v)<v[-1][0]-v[0][0]+1

def frets(v):
    return [int(dict(v)[s]-t) if s in dict(v) else None for s,t in enumerate(TUNING)]

@dataclass(frozen=True)
class Hand:
    previous:tuple
    seen:tuple
    stamp:tuple
    skipped:float
    confidence:float
    active:bool
    def public(self):
        return dict(positions=[frets(g) for g in self.previous],
                    grips=[h.name for h in self.seen],internal=round(self.skipped,3),
                    supported=round(self.confidence,3),active=self.active,
                    model=position.MODEL)

def hear(points,intent):
    if len(points)<5 or not intent.harmonic_run:return None
    selected=[p for p in points if not p.muted and p.together>=.44 and p.strings and p.harmonics]
    if len(selected)<4:return None
    start=selected[-1].t-8.8
    selected=[p for p in selected if p.t>=start][-38:]
    if len(selected)<4:return None
    t=np.asarray([q.t for q in selected])
    s=np.asarray([q.strings for q in selected],'f')
    k=np.asarray([q.harmonics for q in selected],'f')
    shapes=[];ids=[];dead=[];usable=[]
    run=intent.harmonic_run[-5:]
    for j,g in enumerate(run):
        if g.quality not in fretting.FAMILIES or g.root<0:continue
        b=run[j+1].t if j+1<len(run) else t[-1]+.12
        mask=(t>=g.t-.063)&(t<b-.063)
        if mask.sum()==0:continue
        h=chord(g.root,g.quality)
        row=position.position(h,s[mask],k[mask])
        logits=fretting.rank(row,fretting.weights(position.MODEL))
        pool=fretting.palette(h)
        choice=int(np.argmax(logits))
        z=np.exp(log_softmax(logits))
        predicted=float(z@np.array([skipped(q) for q in pool]))
        certainty=float(np.clip((mask.sum()+.2)*.28,0.,1.)*np.clip(.49+z.max(),.42,1.))
        dead.append(predicted);usable.append(certainty)
        shapes.append(pool[choice]);ids.append(h)
    if not shapes:return None
    ratio=float(np.average(dead,weights=usable))
    score=float(np.mean(usable))
    fancy=sum(h.quality in fretting.COLOR for h in ids)
    c=intent.cycle
    edge=sum(p.repeats>=2 for p in c.places if p.voice=='both')
    moving=any(v.slide for v in c.places)
    style=fretting.style(s[t>=t[-1]-6.9])
    active=bool(score>.31 and edge>=2 and (fancy>=.52*len(ids) or ratio>.51)
                 and c.period>=1.11 and (c.confidence>=.58 or moving))
    return Hand(tuple(shapes),tuple(ids),tuple(map(float,style)),ratio,score,active)

def probabilities(h,old,style):
    # Disagreement between learned fingering populations should not
    # force a single player's preferences onto every new guitar.
    x=position.features(h,old[-1],style,old[-3:-1])
    w=fretting.weights(fretting.MODEL)
    baseline=fretting.rank(x[:,:len(w['mean'])],w)
    previous=fretting.rank(x,fretting.weights(position.FORECAST))
    balanced=fretting.rank(x,fretting.weights('fretting_3'))
    return .36*baseline+.18*previous+.46*balanced

def moves(spec,harmonies,intent,variant,rng,continued):
    hand=intent.cycle.fingering
    starts=[next(i for i,v in enumerate(spec) if v.group==k) for k,h in enumerate(harmonies)]
    rows=[(0.,(),hand.previous)]
    profile=np.asarray(hand.stamp,'f')
    old_top=np.median([p[-1][1] for p in hand.previous])
    for n,(h,at) in enumerate(zip(harmonies,starts)):
        if not n and continued and h==hand.seen[-1]:
            rows=[(0.,(hand.previous[-1],),hand.previous)]
            continue
        end=starts[n+1] if n+1<len(starts) else len(spec)
        phase=spec[at].time/max(.2,spec[-1].time)
        target=old_top+(-1 if variant%2 else 1)*np.sin(np.pi*phase)*(2.35+.51*(variant%4))
        slides={v.place.slide for v in spec[at:end] if v.place.slide}
        pool=fretting.palette(h)
        b=fretting.material(h)[0]
        low,top,pos,span=fretting.pose(b)
        warm=np.array([skipped(p) for p in pool])
        fit=np.zeros(len(pool))
        for delta in slides:
            supported=np.array([all(1<=p-TUNING[s]-delta<=21 and p>TUNING[s] for s,p in q) for q in pool])
            if supported.any():fit-=12.*(~supported)
        if n+1==len(starts):fit-=.40*(low%12!=h.root)
        fit-=.124*np.abs(top-target)
        fit+=warm*np.clip((hand.skipped-.18)*1.42,-.45,1.12)
        if intent.cycle.thumb:
            fit-=.54*abs((b>0).sum(1)-4)
        dt=spec[at-1].duration if at else .48
        proposals=[]
        for total,taken,history in rows:
            prev=history[-1]
            old=fretting.pose(fretting.board([prev]))[2][0]
            travel=abs(pos-old)
            song=abs(top-prev[-1][1])
            bass=abs(low-prev[0][1])
            flow=-.40*np.maximum(.0,travel-(2.4+max(0.,dt-.12)*13.))
            flow-=.21*np.maximum(.0,song-6.)
            if n or not continued:
                flow+=.49*((song>=1)&(song<=4))+.23*((bass>=1)&(bass<=6))
                flow-=.31*((song==0)&(bass==0))
            pr=probabilities(h,history,profile)
            q=log_softmax(pr*.76)+fit+flow
            # Diversity among physically plausible routes for the same
            # harmony. Do not perturb timing, intonation or chord identity.
            q+=(.16+.012*(variant%3))*rng.gumbel(size=len(q)).clip(-1.2,1.9)
            for idx in np.argsort(-q)[:4]:
                shape=pool[idx]
                proposals.append((total+float(q[idx]),taken+(shape,),history+(shape,)))
        rows=sorted(proposals,key=lambda p:-p[0])[:3]
    score,grips,_=rows[0]
    # The full position is held even across a two-string return or an
    # isolated thumb. The sounding subset is decided later, never here.
    route=tuple(grips[v.group] for v in spec)
    return route,float(-score/max(1,len(harmonies)-int(continued)))
