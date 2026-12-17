"""Estimate recurring coordination from a performance, not a style table.

A subdivision can belong to a thumb, fingers, the whole hand or a muted
brush. First find a return lag on *attacks* (including empty subdivisions).
Then pool continuous phase, gate, direction and weight within that lag.
Unstable material remains available for free-time phrase development.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
import math
import numpy as np
from .voices import Touchpoint

@dataclass(frozen=True)
class Place:
    offset:float
    voice:str
    gain:float
    bass:float
    fingers:float
    width:float
    low:float
    high:float
    brush:float
    up:float
    certainty:float
    repeats:int
    variation:float
    slide:int=0
    arrival:float=0.
    connected:float=0.
    rub:tuple=()
    dull:float=0.
    attack:tuple=()
    sustain:float|None=None
    strokes:tuple=()
    def public(self):
        return dict(at=round(self.offset,4),part=self.voice,accent=round(self.gain,3),
                   lower=round(self.low,3),upper=round(self.high,3),direction=round(self.up,3),
                   weight=round(self.certainty,3),returns=self.repeats,slide=self.slide,arrive=round(self.arrival,3),
                   link=round(self.connected,3),sustain_db=round(self.sustain,2) if self.sustain is not None else None,
                   excitation=[round(float(a),3) for a in self.attack])

@dataclass(frozen=True)
class Cycle:
    period:float
    origin:float
    confidence:float
    same:float
    places:tuple
    thumb:bool
    delay:float
    repeated:int
    entry:int=-1
    due:float=-1.
    observed:float=0.
    rate_support:float=0.
    changes:tuple=()
    lock:object=None
    corrected_ratio:float=1.
    # Soft returns do not define a new harmonic phase or a possible
    # entry. Keep them out of the metrical index of the fretted hand.
    returns:tuple=()
    fingering:object=None
    coordination:object=None
    approach:tuple=()
    def public(self):
        return dict(seconds=round(self.period,5),original_seconds=round(self.observed,5),
                rate_support=round(self.rate_support,4),origin=round(self.origin,5),grip=float(round(self.same,3)),
                reliability=round(self.confidence,3),separate_fingers=self.thumb,
                matched=int(self.repeated),opening=int(self.entry),pattern=[p.public() for p in self.places],
                quiet_returns=[p.public() for p in self.returns],
                approach=list(self.approach),
                fretted=self.fingering.public() if self.fingering else None,
                harmonic_changes=[m.describe() for m in self.changes],
                harmonic_clock=vars(self.lock) if self.lock else None,
                rate_ratio=round(self.corrected_ratio,6))

    def advance(self,i,j=1):
        ix=(i+j)%len(self.places)
        a=self.places[ix].offset-self.places[i].offset
        return a+(self.period if a<.003 else .0)

    def openings(self,after):
        ans=[]
        for i,p in enumerate(self.places):
            if p.voice=='brush':continue
            r=self.origin+p.offset
            step=math.ceil((after-r-min(.022,.014*self.period))/self.period)
            t=max(after,r+step*self.period)
            ans.append((t,i))
        return sorted(ans)

    def entrance(self,after):
        options=self.openings(after)
        if self.entry>=0 and self.due>=after-.024:
            return max(after,self.due),self.entry
        if self.entry>=0:
            # A rendered sweep has a fixed phase. Moving a held downstroke
            # to an earlier upstroke changes the entire following pattern.
            # Only a rotationally equivalent figure can start elsewhere.
            return next((t,i) for t,i in options if self.equivalent(i))
        played=[(i,p) for i,p in enumerate(self.places) if p.voice!='brush']
        if len(played)==2 and min(p.repeats for _,p in played)>=3 and self.confidence>=.80:
            # A short pickup followed by a long held stroke is perceived
            # as a pair. Missing the first attack is not permission to cut
            # into a player's rest: wait for the head of the next group.
            best=min(played,key=lambda q:self.advance(q[0]))[0]
            if self.advance(best)<.39*self.period:
                opening=next(t for t,i in options if i==best)
                if opening-after<1.44:return opening,best
        def value(v):
            t,i=v
            p=self.places[i]
            wait=t-after
            # Avoid leading an answer with the tail of an ornament.
            pickup=(self.places[i-1].voice!='brush' and self.advance((i-1)%len(self.places))<.208)
            return (wait-.094*p.certainty-.062*p.gain-.073*(p.repeats>1)+.21*pickup
                    -.16*(p.voice=='both')-.095*(i==0)+.071*(p.voice=='high'))
        return min(options,key=value)

    def equivalent(self,i):
        if i==self.entry:return True
        a=b=0.
        for j in range(len(self.places)):
            x=(self.entry+j)%len(self.places);y=(i+j)%len(self.places)
            p,q=self.places[x],self.places[y]
            if p.voice!=q.voice:return False
            if not self.thumb and (p.up-.5)*(q.up-.5)<0:return False
            if abs(p.gain-q.gain)>.23 or abs(p.width-q.width)>.28:return False
            if abs(p.low-q.low)>.12 or abs(p.high-q.high)>.12:return False
            if p.slide!=q.slide:return False
            a+=self.advance(x);b+=self.advance(y)
            if abs(a-b)>.027:return False
        return True

def affinity(c):
    """Profile of matching attack pairs, including confidence and changes
    of register. The interval itself is never restricted to a named meter.
    """
    t=np.array([p.t for p in c])
    g=np.array([p.gain for p in c])
    e=np.array([p.evidence for p in c])
    f=np.array([p.fingers-p.bass for p in c])
    m=np.array([p.together for p in c])
    h=np.array([max(p.lower,p.upper) for p in c])
    weight=(.44+.56*e)*np.minimum(1.,g**.61)
    d=lambda a:np.abs(a[None,:]-a[:,None])
    directions=np.array([(p.up-.5)*2.*p.sweep for p in c])
    alike=np.exp(-.44*d(f)-.31*d(np.log(g+.071))-.48*d(m)-.13*d(np.log(h+.094))
                 -.32*d(directions))
    return t,weight,alike

def lags(c,pulse):
    if len(c)<4:return []
    c=c[-54:]
    t,w,alike=affinity(c)
    span=t[-1]-t[0]
    dt=t[None,:]-t[:,None]
    near=(dt>=.63)&(dt<=min(6.41,span*.799))
    a,b=np.where(near)
    if len(a)<2:return []
    shifts=dt[a,b]
    tau=float(np.clip(.089*pulse,.033,.065))
    # Find the most supported lag estimates by weighting similar contacts.
    # Work on pair distances so chords or grip choices cannot vote more
    # times merely by containing more strings.
    shape=alike[a,b]
    cross=w[a]*w[b]*(.32+.68*shape)
    order=np.argsort(shifts)
    z=shifts[order]
    bins=np.zeros(664)
    np.add.at(bins,np.rint(z*100).astype(int),cross[order])
    r=np.arange(-15,16)
    kernel=np.exp(-.5*(r/(tau*100.))**2)
    salience=np.convolve(bins,kernel,'same')
    strong=np.flatnonzero((salience>np.roll(salience,1))&(salience>=np.roll(salience,-1))&(salience>.41))
    out=[]
    for j in strong:
        v=j*.01
        for _ in range(2):
            impact=cross*np.exp(-.5*((shifts-v)/tau)**2)
            if not impact.sum():break
            v=float(np.sum(impact*shifts)/impact.sum())
        if v<.613:continue
        # Symmetric reliability: predicting an attack where the other
        # iteration leaves room counts as a mismatch in either direction.
        def nearest(delta):
            pred=t+delta
            valid=(pred>=t[0]-1.52*tau)&(pred<=t[-1]+1.52*tau)
            dist=abs(pred[:,None]-t[None,:])
            ix=np.argmin(dist,axis=1)
            residual=dist[np.arange(len(t)),ix]
            hit=np.exp(-.5*(residual/(tau*1.23))**2)*valid
            color=alike[np.arange(len(t)),ix]
            return (sum(hit*w*(.70+.30*color)),sum(w*valid),sum(hit>.42),sum(hit*color))
        left=nearest(v);right=nearest(-v)
        n=min(left[2],right[2])
        if n<2:continue
        coverage=(left[0]+right[0])/max(.02,left[1]+right[1])
        aligned=abs(v/pulse-round(v/pulse))
        # Beat agreement is a mild prior. Unmetered pairs can establish
        # an independent hand motion (and the beat tracker can be wrong).
        trust=float(coverage*(.817+.183*min(1.,n/4))*(.90+.10*np.exp(-.5*(aligned/.17)**2)))
        advantage=.108*min(1.,n/len(t))+.046*min(1.,n/5)
        out.append((trust+advantage,v,trust,int(n),coverage))
    return sorted(out,reverse=True)

def centers(c,period,origin,tau):
    # Cluster in circular time with no preferred beat divisions. Spacing
    # is in seconds including a delayed upbeat and a player's local push.
    ordered=sorted(c,key=lambda p:(p.t-origin+tau)%period-tau)
    blocks=[]
    for point in ordered:
        phase=(point.t-origin+tau)%period-tau
        if not blocks or phase-blocks[-1][0][0]>tau:blocks.append([])
        blocks[-1].append((phase,point))
    if len(blocks)>1 and period+blocks[0][0][0]-blocks[-1][-1][0]<tau:
        blocks[0]=[(p-period,c) for p,c in blocks.pop()]+blocks[0]
    # A broad pick stroke or slide can have two estimates in one pass.
    # A contact in that pass cannot get two votes on gate or centre.
    i=0
    while i+1<len(blocks):
        a,b=blocks[i:i+2]
        if (min(len(a),len(b))==1 and len(a)+len(b)>=4 and
            b[0][0]-a[-1][0]<.42*tau and b[-1][0]-a[0][0]<1.65*tau):
            blocks[i:i+2]=[a+b]
        else:i+=1
    for i,items in enumerate(blocks):
        at=float(np.median([u for u,p in items]))
        visits={}
        for u,p in items:
            cost=(abs(u-at)/tau+.35*(1.-p.evidence)+.23*p.muted-.14*min(1.,p.gain)
                    -.091*min(.87,max(p.lower,p.upper)))
            k=round((p.t-origin-at)/period)
            if k not in visits or cost<visits[k][0]:visits[k]=cost,u,p
        blocks[i]=[(u,p) for cost,u,p in visits.values()]
    return blocks

def infer(contacts,events,feel,*,correct=True):
    if len(contacts)<4:return None
    # Retain rhythmic brushes for expression, but never let them establish
    # a metre on their own. Pitch-only grace taps need acoustic support.
    valid=[p for p in contacts if not p.muted and p.index>=0 and p.gain>.331]
    if len(valid)<4:return None
    valid=valid[-54:]
    poly=sum(v.together>=.48 for v in valid)/len(valid)
    if poly<.41:return None
    lag=lags(valid,feel.local)
    from . import coordination
    lock=coordination.estimate(events,lag)
    joint=bool(lock and lock.override)
    if joint:
        period,trust,n=lock.hands,lock.confidence,lock.hits
    else:
        if not lag:return None
        _,period,trust,n,coverage=lag[0]
        if trust<.541 or n<max(2,len(valid)*.258):return None
        if n==2 and len(valid)>5 and trust<.65:return None
    tau=float(np.clip(.175*feel.local,.069,.171))
    if joint:tau=max(tau,.123)
    start=valid[0].t
    inside=[v for v in contacts if v.t>=start-.060]
    end=inside[-1].t
    groups=centers(inside,period,start,tau)
    from .period import refine
    observed=period
    support=0.
    if trust>=.62 and abs(getattr(feel,'motion',.0))<.03:
        period,support=refine(valid,feel,period,start,groups)
        if abs(period-observed)>.0006:
            groups=centers(inside,period,start,tau)
    places=[]
    velocity=np.median([p.gain for p in valid])
    for group in groups:
        d=np.asarray([a for a,c in group])
        peers=[c for a,c in group]
        marks=max(1,len({round((v.t-start-np.mean(d))/period) for v in peers}))
        first=start+np.mean(d)
        count=max(1,math.floor((end-first+.045)/period)+1)
        u=np.array([(.63+.37*v.evidence)*(.88+.12*(v.t-start)/(end-start+.001)) for v in peers])
        u/=u.sum()
        def avg(attr):return float(sum(getattr(p,attr)*w for p,w in zip(peers,u)))
        certainty=float(np.clip(marks/count*(.55+.45*avg('evidence')),.0,1.))
        noisy=avg('muted')
        mass=avg('gain')/max(.11,velocity)
        matched=sum(not p.muted and p.index>=0 for p in peers)
        if (noisy>=.36 or (not matched and (marks<2 or avg('evidence')<.6))
            or (marks==1 and count>=2 and mass<.74)):
            if mass<.058 or (marks==1 and (mass>.65 or noisy<.5 and not matched)):continue
            if marks<2 and count>=2 and not any(p.muted and p.index<0 for p in peers):continue
            if marks==1 and count>=2 and any(
                abs((q.t-start-np.mean(d)+period*.5)%period-.5*period)<.18 and
                q.muted and not any(q is c for c in peers) and q.gain>avg('gain')*.83
                for q in inside):continue
            voice='brush'
        else:
            if count>=3 and marks==1:continue
            if count>=2 and marks==1 and certainty<.338:continue
            bass=avg('bass');high=avg('fingers')
            if high<.41 and high+.19<bass and avg('sweep')<.45:voice='low'
            elif bass<.416 and bass+.18<high and avg('sweep')<.61:voice='high'
            else:voice='both'
        phase=float(d@u)
        def hold(label):
            lengths=np.asarray([getattr(p,label) for p in peers])
            if len(peers)<3:return float(lengths@u)
            # A single change of grip can truncate a chord. Do not damp
            # every subsequent occurrence of the chord at that instant.
            return float(.34*(lengths@u)+.66*np.median(lengths))
        heard=[(q.attack,f) for q,f in zip(peers,u) if not q.muted and len(q.attack)==6]
        finger=()
        if heard:
            estimates,confidence=zip(*heard)
            finger=tuple(map(float,np.average(estimates,axis=0,weights=confidence)))
        hand=tuple(q.character for q in sorted(peers,key=lambda w:w.t)
                   if not q.muted and q.character and q.together>=.45 and q.index>=0)
        places.append(Place(phase,voice,float(mass),avg('bass'),avg('fingers'),avg('sweep'),
                hold('lower'),hold('upper'),avg('spread'),avg('up'),certainty,int(marks),float(np.std(d)),
                connected=avg('bridge'),attack=finger,strokes=hand))
    if not places:return None
    # A pat across the strings and the actual chord that follows it can
    # produce several peaks. Never re-strike on each of these reflections.
    places=[p for p in places if p.voice!='brush' or all(
            (abs((q.offset-p.offset+.5*period)%period-.5*period)>(
            .131 if q.voice!='brush' else .105) or
            (q.voice=='brush' and (p.repeats,p.certainty)>(q.repeats,q.certainty)))
             for q in places if q is not p)]
    places.sort(key=lambda p:p.offset)
    filtered=[]
    for v in places:
        if filtered and (v.offset-filtered[-1].offset<(.09 if 'brush' in (v.voice,filtered[-1].voice) else .077)):
            if (v.voice!='brush',v.certainty)>(filtered[-1].voice!='brush',filtered[-1].certainty):filtered[-1]=v
        else:filtered.append(v)
    places=filtered
    played=[p for p in places if p.voice!='brush']
    if len(played)<2 or len(played)>23:return None
    if sum(p.repeats>=2 for p in played)<2:return None
    if np.mean([p.certainty for p in played])<.604:return None
    # Rhythm implied by a single end fragment is not a reliable clock for
    # the rest of a group. Reject a turn that has already left this feel.
    returning=[p.offset for p in played if p.repeats>=2]
    last=valid[-min(4,len(valid)):]
    miss=[min(abs((v.t-start-a+.5*period)%period-.5*period) for a in returning) for v in last]
    if len(valid)>9 and min(miss)>.076:return None
    thumb=bool(np.median([p.brush for p in played])<.024 and
           (any(p.voice!='both' for p in played) or np.mean([p.width for p in played])<.7))
    same=float(np.mean([p.together for p in valid]))
    ratio=1.
    if correct and hasattr(feel,'reliable'):
        from . import steadiness
        aligned=steadiness.choose(valid,feel,period,observed,trust,support,lock)
        ratio=aligned/period
        center=float(np.mean([p.t for p in valid]))
        start=center+(start-center)*ratio
        period=aligned
        places=[replace(p,offset=p.offset*ratio) for p in places]
    return Cycle(float(period),float(start),float(trust),same,tuple(places),thumb,
                 float(np.mean([p.variation for p in played])),int(n),observed=observed,
                 rate_support=support,lock=lock,corrected_ratio=float(ratio))
