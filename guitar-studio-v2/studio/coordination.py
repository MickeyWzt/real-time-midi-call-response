"""Estimate independent left- and right-hand cycles from played chords.

A session can start halfway through the measure. Short right-hand figures
can recur several times under one grip, or only coincide at the beginning
of successive grips. Infer the relation from the overlap actually heard.
"""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class Lock:
    first:float
    interval:float
    hands:float
    confidence:float
    hits:int
    override:bool

def grips(events):
    # Root stays fixed through a missed string or a suspended ornament.
    # A harmonic label supported by just one attack is a possible pickup.
    groups=[]
    for g in events:
        if not g.multi or g.up is None or g.root<0:continue
        if groups and groups[-1][-1].root==g.root:groups[-1].append(g)
        else:groups.append([g])
    # Merge an isolated disagreement inside a longer stable span only.
    rows=[]
    for g in groups:
        if len(rows)>=2 and len(rows[-1])==1 and rows[-2][0].root==g[0].root:
            rows.pop()
            rows[-1].extend(g)
        else:rows.append(g)
    return rows

def overlap(events,seconds):
    times=np.asarray([v.t for v in events])
    ups=np.asarray([v.up for v in events])
    # A late release can bias the first estimate. Match one stroke in
    # each pass; the unmatched end of the phrase supplies no negative vote.
    def pairs(d):
        target=times+d
        inside=(target>=times[0]-.084)&(target<=times[-1]+.084)
        k=np.flatnonzero(inside)
        if not len(k):return np.zeros(0),0.
        delta=np.abs(target[k,None]-times)
        delta+=.052*(ups[k,None]!=ups)
        best=delta.argmin(axis=1)
        valid=(delta[np.arange(len(k)),best]<.125)&(ups[k]==ups[best])
        pk=best[valid];used=np.unique(pk,return_index=True)[1]
        return abs(times[pk[used]]-times[k[valid][used]]),len(k)
    for _ in range(2):
        a,l=pairs(seconds);b,r=pairs(-seconds)
        d=np.r_[a,b]
        if min(len(a),len(b))<2:return 0.,0,seconds
        error=float(np.median(d))
        if abs(seconds-error)<.004:break
        seconds=error
    quality=np.sum(np.exp(-.5*((d-error)/.071)**2))/max(1,l+r)
    return float(quality),min(len(a),len(b)),error

def estimate(events,lag):
    if events is None or len(events)<6:return None
    groups=grips(events)
    if len(groups)<2 or len(groups)>6:return None
    active=[v for row in groups for v in row]
    if len(active)<6 or len(active)<.74*len(events):return None
    if len(groups[-1])<2 and len(groups[-2])<5:return None
    if min(map(len,groups[:-1]))<3:return None
    t=np.asarray([g[0].t for g in groups])
    gaps=np.diff(t)
    p=float(np.median(gaps))
    if not 1.17<p<6.37 or abs(gaps-p).max()>.13:return None
    if groups[0][0].up!=groups[1][0].up and len(gaps)==1:return None
    preferred=None
    if lag:
        _,period,trust,n,*_=lag[0]
        multiple=max(1,round(p/period))
        if (abs(p-period*multiple)<max(.089,p*.04) and trust>=.607
            and n>=max(2,len(active)*.258)):
            preferred=Lock(float(t[-1]),p,period,trust,n,False)
            # Does a shorter subdivision actually contain the same
            # pattern of omissions and reversals in successive passes?
            if multiple<3 or overlap(active,period)[0]>.86:return preferred
        elif period>p and trust>.84 and overlap(active,period)[0]>.91:
            # The recording may have started in the middle of a grip.
            # A partial chord interval cannot overrule the stronger hand.
            return None
    # A span longer than four fifths of the excerpt is only proposed
    # with explicit harmonic corroboration and at least two re-attacks.
    scores=[]
    for i in range(1,min(9,math.floor(p/.62))+1):
        tau=p/i
        quality,n,period=overlap(active,tau)
        if n<2 or quality<.77:continue
        if n==2 and (quality<.92 or i>1 or len(groups[-1])<2):continue
        if i>1 and n<.42*len(active):continue
        if preferred and quality<.80:continue
        if abs(p-period*i)>max(.106,.032*p):continue
        scores.append((quality+.23*min(1.,n/len(active)),period,quality,n))
    if not scores:return preferred
    _,period,quality,n=max(scores)
    # Never replace convincing repetition merely because the last grip
    # was a little early. A new hypothesis has to explain real absences.
    if preferred and (n<3 or quality<overlap(active,preferred.hands)[0]+.026):return preferred
    if not preferred and lag and lag[0][2]>.76:
        old=lag[0][1]
        if abs(old/period-round(old/period))<.047 or abs(period/old-round(period/old))<.047:return None
        if abs(p/old-round(p/old))<.09:return None
    conf=min(.92,.48*quality+.23+.13*min(1.,n/4))
    return Lock(float(t[-1]),p,period,conf,n,True)

def turns(cycle,core):
    """Absolute handover times projected onto the actual planned strokes."""
    lock=cycle.lock
    if not lock or cycle.thumb or cycle.due<0 or len(core)<3:return ()
    count=round(lock.interval/cycle.period)
    div=max(1,round(cycle.period/lock.interval))
    if not (1<=count<=9 or 2<=div<=4):return ()
    pace=cycle.period/div if div>1 else cycle.period*count
    if abs(pace-lock.interval)>max(.128,.047*pace):return ()
    # Anchor to a played stroke, never to the reply's midpoint. A missed
    # or silent phase can defer a change to the next substantial attack.
    near,j=min((abs((lock.first-cycle.origin-p.offset+.5*cycle.period)%cycle.period-.5*cycle.period),k)
               for k,p in enumerate(cycle.places) if p.voice!='brush')
    if near>.132:return ()
    ref=cycle.origin+cycle.places[j].offset
    ref+=round((lock.first-ref)/cycle.period)*cycle.period
    at=ref+math.ceil((cycle.due+.101-ref)/pace)*pace-cycle.due
    found=[]
    while at<=core[-1][0]+.095:
        error,k=min((abs(t-at)+.065*(i!=j and div==1)+.048*(p.voice=='high'),k) for k,(t,i,p) in enumerate(core))
        if error<min(.34,.156*pace) and k and (not found or found[-1]<k):
            found.append(k)
        at+=pace
    return tuple(found[:5])

def periodic_changes(cycle,events,evidence):
    """Recover a slower or faster left hand from sounding segments.

    A stable change phase survives even if partial strokes imply several
    contradictory chord names. Require two changes and two complete
    hand motions. Leave an independently established clock alone.
    """
    if cycle.lock or cycle.thumb or cycle.confidence<.63 or len(events)<8 or len(evidence)<3:return cycle
    from dataclasses import replace
    segs=[s for i,s in enumerate(evidence) if i==0 or s['root']!=evidence[i-1]['root']]
    if len(segs)<3:return cycle
    t=np.asarray([s['start'] for s in segs])
    if np.median([u['root_conf'] for u in segs])<.42:return cycle
    if abs(events[0].t-t[0])<.25:t[0]=events[0].t
    period=cycle.period
    times=np.asarray([g.t for g in events if g.multi])
    if len(times)<6:return cycle
    scores=[]
    for ratio in (1.,.5,2.,3.,4.,1./3.,.25):
        d=period*ratio
        if d<.92 or d>5.62:continue
        if abs(np.median(np.diff(t))-d)>.23:continue
        for j,p in enumerate(cycle.places):
            if p.voice=='brush':continue
            anchor=cycle.origin+p.offset
            guess=anchor+np.rint((t-anchor)/d)*d
            if np.any(abs(guess-t)>min(.374,.26*d)):continue
            if abs(np.diff(guess)-d).max()>.002:continue
            residual=abs(times[:,None]-guess)
            score=residual.min(0)
            if score.max()>.131:continue
            onset=times[residual.argmin(0)]
            if min(np.diff(np.searchsorted(times,onset)))<2:continue
            phase_cost=float(np.mean(abs(guess-t))+.94*score.mean()+.028*(1.-p.certainty))
            scores.append((phase_cost,j,d,float(onset[-1]),len(t)))
    if not scores:return cycle
    e,j,d,t,n=min(scores)
    if e>.185:return cycle
    strength=float(np.clip((.82-.81*e)*(.82+.24*cycle.confidence),.61,.88))
    return replace(cycle,lock=Lock(t,d,period,strength,n-1,False))

def pickup(c):
    """A pickup or thumb/finger pair inside an established vamp.

    When there is only one known harmony there are no observed change
    intervals. The next recurrence of the first accent is still a more
    credible point to move than the second half of a split stroke.
    """
    if c.lock or c.entry<1 or c.period<1.43 or c.confidence<.58:return False
    hand=c.fingering
    if not hand or not hand.active or len(hand.seen)!=1 or hand.confidence<.42:return False
    first=c.places[0]
    if first.repeats<2 or first.voice not in ('both','low'):return False
    wait=(first.offset-c.places[c.entry].offset)%c.period
    return .235<wait<min(1.63,.49*c.period)

def handover(cycle,spec,slots,run):
    """Continue an unfinished grip only until its next scheduled change."""
    m=cycle.lock
    if run and len(slots)>1 and pickup(cycle):
        final=cycle.fingering.seen[-1]
        return (run[-1].root==final.root and run[-1].quality==final.quality
             and spec[slots[1]].phase==0)
    if not m or not run or len(slots)<2 or cycle.due<0 or cycle.thumb:return False
    if m.confidence<.62 or m.interval<.91:return False
    rel=cycle.due-m.first
    if not .144<rel<m.interval-.114:return False
    if abs(run[-1].t-m.first)>.39 or run[-1].confidence<.17:return False
    # The next change must be timed from a real grip, not a proposed slot.
    deviation=abs(spec[slots[1]].time+rel-m.interval)
    return deviation<min(.31,.128*m.interval)
