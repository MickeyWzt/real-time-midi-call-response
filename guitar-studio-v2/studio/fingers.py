"""Plan and play a lower voice without displacing the composed melody.

A measured mixture of single notes, separate thumb notes and pinches is
different from a uniform strum. Compare actual feasible string assignments
and coarticulation, not merely a putative chord label above each beat.
"""
from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import numpy as np
from . import countervoice,grips
from .strings import TUNING

def measured(events,intent):
    if len(events)<6 or intent.support or intent.strummed:return None
    counts=np.asarray([len(g.notes) for g in events])
    lo=np.asarray([min(g.notes) for g in events])
    top=np.asarray([max(g.notes) for g in events])
    wide=(top-lo>=8)
    singles=(counts==1)
    touches=np.asarray([g.spread for g in events if g.multi])
    if len(touches)<2 or singles.sum()<2 or not .116<=1.-singles.mean()<=.781:return None
    if np.median(touches)>.036 or not np.any(wide):return None
    thumb=(lo<=53)&(singles|wide)
    if np.sum(wide)<2 and np.sum(thumb)<2:return None
    h=np.asarray([(p-TUNING[s]) for g in events for s,p in g.strings if p>TUNING[s]])
    return dict(rate=float(np.mean(~singles)),thickness=float(np.mean(counts>=3)),
             bass=float(np.median(lo[thumb])) if thumb.any() else float(np.percentile(lo,19)),
             fret=float(np.median(h)) if h.size else 3.,reach=float(np.median((top-lo)[wide])),
             spread=float(np.median(touches)))

@lru_cache(640)
def support(melody,allowed,root):
    # Compose the bass independently, allowing nonadjacent strings.
    # Keep a compact set of plausible shapes for each actual interval.
    variants=[]
    for s,t in enumerate(TUNING):
        if not t<=melody<=t+22:continue
        single=((s,melody),)
        variants.append(single)
        if s<1:continue
        for a in range(s):
            for pc in allowed:
                for b in range(TUNING[a]+(pc-TUNING[a])%12,min(melody-2,TUNING[a]+13),12):
                    pair=((a,b),)+single
                    if not grips.possible(pair) or b>=melody-2:continue
                    variants.append(pair)
                    if melody-b<7 or a+1>=s:continue
                    middles=[]
                    for r in range(a+1,s):
                        for color in allowed:
                            if color==b%12 and color!=root:continue
                            tone=TUNING[r]+(color-TUNING[r])%12
                            if not b+3<=tone<=melody-3 or b<47 and tone-b<5:continue
                            triple=(pair[0],(r,tone),single[0])
                            if not grips.possible(triple):continue
                            width=len({p%12 for _,p in triple})
                            dist=.5*abs(tone-.52*melody-.48*b)+.18*(tone-TUNING[r])-width
                            middles.append((dist,triple))
                    for _,shape in sorted(middles)[:2]:variants.append(shape)
    if not variants:raise ValueError('The melody lies outside the fretboard.')
    def position(g):return min((p-TUNING[s] for s,p in g if p>TUNING[s]),default=0)
    return (tuple(variants),np.asarray([x[0][1] for x in variants]),
             np.asarray([position(x) for x in variants]),
             np.asarray([x[-1][0] for x in variants]),
             np.asarray([len(x) for x in variants]))

def place(row,style,log_width,log_bass,intent,events):
    # Rank the need for a thumb relative to other places in this phrase.
    # A model can correctly distinguish stronger positions and still be
    # overconfident in a single global density for a particular guitar.
    length=len(row)
    width=log_width[:length]
    power=np.asarray([p.level for p in row])
    increments=np.asarray([p.gap*intent.pulse for p in row])
    starts=np.asarray([p.pos for p in row])
    accents=np.abs(starts-np.rint(starts))
    full=np.asarray([j==0 or ev.harm!=row[j-1].harm for j,ev in enumerate(row)])
    low=np.asarray([p.pitch<=style['bass']+4. for p in row])
    activity=np.logaddexp.reduce(width[:,1:],1)-width[:,0]
    tendency=np.clip(activity-np.median(activity),-2.3,2.3)*.58
    tendency+=.63*(.5-accents)+.47*(power-power.mean())+.65*full
    tendency+=np.clip(np.log(increments/.28),-1.35,.41)-1.67*low
    tendency[-1]+=.63
    rate=.66*style['rate']+.34*float(np.mean(1.-np.exp(width[:,0])))
    count=round(np.clip(rate*length,.8,length*.64))
    selected=np.zeros(length,int)
    for _ in range(count):
        j=int(np.argmax(tendency))
        if tendency[j]<-1.9:break
        selected[j]=2
        if increments[j]>.249 and (full[j] or j==length-1 or
           width[j,2]>width[j,1]-.18 or style['thickness']>.22 and accents[j]<.135):
            selected[j]=3
        tendency-=1.01*np.exp(-.5*((starts-starts[j])*.89/.555)**2)
        tendency[j]=-100.
    prev=events[-1].strings
    lanes=np.array([prev[-1][0]])
    positions=np.array([style['fret']])
    bass=np.array([style['bass']])
    costs=np.zeros(1)
    back=[]
    for j,p in enumerate(row):
        root=p.harm.root
        choices,b,h,s,n=support(p.pitch,tuple(p.harm.notes),root)
        target=selected[j]
        voice=n>1
        interval=p.pitch-b
        lo=log_bass[j,(interval-1).clip(0,countervoice.REACH-1)]
        local=np.where(voice,-.39*lo+.109*abs(b-style['bass'])+.049*abs(interval-style['reach']),.0)
        local+=np.where(voice,.84*(b%12!=root)*(.52+.71*full[j]),.0)
        local+=.08*abs(h-style['fret'])+.047*h
        # Permit occasional omissions if the closest reachable thumb
        # would require a large shift in the middle of a run.
        if target:local+=4.28*(~voice)+.71*abs(n-target)
        else:local+=6.6*voice
        local+=.28*(n==3)*(np.abs(np.sin(np.pi*p.pos))>.41)
        # Prune only after actual intervals and fret pitches are known.
        cap=min(18,len(h))
        ids=np.argpartition(local,cap-1)[:cap]
        yy=h[ids];ss=s[ids];ll=b[ids]
        travel=abs(positions[:,None]-yy[None,:])
        rate=increments[j-1] if j else .61
        edge=(.132*travel+.87*np.maximum(.0,travel-2.64-rate*9.)
                  +.14*abs(lanes[:,None]-ss[None,:]))
        if target:edge+=.057*np.maximum(.0,abs(bass[:,None]-ll[None,:])-2.)
        mat=costs[:,None]+edge
        at=mat.argmin(0)
        costs=mat.min(0)+local[ids]
        back.append((at,[choices[i] for i in ids]))
        positions=yy;lanes=ss;bass=np.where(n[ids]>1,ll,bass[at])
    route=[];ix=int(costs.argmin())
    for link,block in reversed(back):
        route.append(block[ix]);ix=int(link[ix])
    return list(reversed(route)),float(np.min(costs)/length)

def express(played,style,rng):
    out=[]
    for g in played:
        if not g.multi:
            out.append(g);continue
        width=len(g.strings)
        # Thumb is independent of the fingers. For some pinches a
        # simultaneous treble voice precedes it by several milliseconds.
        spread=np.clip(style['spread']*.65,.006,.021)
        times=rng.normal(0.,spread*.28,width)
        times[0]-=spread*rng.uniform(-.12,1.03)
        times=np.clip(times-times.min(),.0,min(.032,.34*g.duration))
        proportion=np.full(width,.76)
        proportion[0]=rng.uniform(.78,.96)
        proportion[-1]=rng.uniform(1.08,1.22)
        proportion*=width**.5/np.linalg.norm(proportion)
        out.append(replace(g,offsets=tuple(map(float,times)),spread=float(times.max()),
              up=None,dynamics=tuple(map(float,proportion)),articulation='finger'))
    return out
