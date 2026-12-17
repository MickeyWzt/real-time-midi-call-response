"""Select an opening in an imported take. Never run on a live input."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import next_contact as m,rest_ear

RESIDUAL='waiting_1'

@dataclass(frozen=True)
class Entry:
    wait:float
    minimum:float
    meter:float
    survival:float
    probability:float
    low:float
    high:float
    source:str='motion'

def reprised_gap(events,f,age):
    """A rest already played after a similar staccato pair is evidence.

    Require a repeated spacing and contour followed by a real release.
    A slow held single note on its own does not supply such a rest.
    """
    if len(events)<7 or age<.41 or age-events[-1].duration<.20:return
    t=np.array([v.t for v in events])
    p=np.array([max(v.notes) for v in events])
    gaps=np.diff(t)
    if abs(p[-2]-p[-1])>3:return
    matches=[]
    for j in range(1,len(events)-2):
        span=gaps[j]
        if not (max(.63,1.56*gaps[-1],age+.066)<span<age+1.14):continue
        if abs(gaps[j-1]-gaps[-1])>min(.054,.16*gaps[-1]):continue
        if abs((p[j]-p[j-1])-(p[-1]-p[-2]))>1:continue
        if events[j].duration>.71*span:continue
        scale=gaps[-1]/gaps[j-1]
        wait=span*(.76+.24*scale)-age
        if wait>0.:matches.append((abs(scale-1.)+.05*abs(p[j]-p[-1]),wait))
    if matches:return float(min(matches)[1])

def accent(events,f,end,floor):
    # Support must come from several independent gaps as well as an
    # actual metrical concentration. Do not impose a binary subdivision.
    if len(events)<9 or f.reliable<.63 or abs(f.motion)>.036:return
    t=np.array([g.t for g in events[-28:]])
    b=f.local
    if b<.36:return
    on=np.abs(np.diff(t)/b-1.)<.115
    if on.sum()<max(4,.30*len(on)):return
    z=np.exp(2j*np.pi*(t-f.anchor)/b)
    if abs(z.mean())<.52:return
    t0=f.anchor+np.ceil((end+floor-f.anchor-.001)/b)*b
    near=t0-end
    if near>min(.49,1.02*b):return
    return float(max(floor,near))

def bar(events,f,due):
    """Evidence for the player's own accents on the inferred pulse.

    A quiet lead-in on an offbeat may have support even if few notes land
    there. On free time the bar provides no guidance at all.
    """
    b=f.local
    h=events[-26:]
    t=np.array([e.t for e in h])
    p=np.asarray([(z-f.anchor)/b for z in t])
    level=np.array([v.gain for v in h]).clip(.31,1.74)
    after=np.diff(t,append=t[-1]+h[-1].duration)
    a=level**.37*np.clip(after/b,.21,1.06)**.54*np.exp((t-t[-1])/(16*b))
    points=(due-f.anchor)/b
    width=np.clip(.033+f.spread*.29,.032,.063)/b
    def response(g):
        r=g-np.round(g)
        return np.exp(-.5*(r/width)**2)
    phase=np.abs(np.average(np.exp(2j*np.pi*p),weights=a))
    together=(response(points[:,None]-p)@a)/a.sum()
    support=.55*response(points)+.45*together/(.25+.7*phase)
    return support.clip(0.,1.)*max(0.,min(1.,(f.reliable-.34)*2.24))

def posterior(total,remaining,age):
    # Right-censor the first forecast, then let an audible release inform
    # the uncertainty. Interpolate before conditioning and keep the rest bin.
    conditional=np.interp(m.GRID+age,m.GRID,total[:-1],right=0.)
    survived=conditional.sum()+total[-1]
    p=np.r_[conditional,total[-1]]/max(1.e-9,survived)
    amount=np.clip(.64+np.log(max(.004,survived))*.117,.19,.64)
    amount*=min(1.,conditional.sum()/.061)
    mix=p*amount+remaining*(1.-amount)
    return mix,float(survived)

def edge(y,sr):
    """Energy slope near the edit excluding the short terminal taper."""
    width=max(2,round(sr*.021))
    recent=np.asarray(y[max(0,len(y)-6*width-round(.013*sr)):len(y)-round(.013*sr)],'d')
    if len(recent)<4*width:return 0.
    return float(10*np.log10((1.e-10+np.mean(recent[-width:]**2))/(1.e-10+np.mean(recent[:-width]**2))))

def evaluate(events,f,end,release,total,remaining,style='natural',*,audio=None,slope=0.):
    age=end-events[-1].t
    if age<-.001:return None
    u=max(0.,age)
    gaps=np.diff([g.t for g in events[-15:]])
    typical=np.median(gaps)
    min_age=np.clip(.51*typical,.078,.226)
    floor=max(0.,release-end+.013,min_age-u)
    if floor>.56:return None
    prediction,survival=posterior(total,remaining,u)
    evidence=.54*remaining+.46*audio if audio is not None else remaining
    p=.23*prediction+.77*evidence
    if not np.isfinite(p).all():return None
    low,high=.02*np.searchsorted(p.cumsum(),[.19,.86])
    rest=reprised_gap(events,f,u)
    if rest is not None and rest>=floor and p[m.BINS-1]<.55:
        return Entry(rest,floor,0.,survival,float(p[:-1][abs(m.GRID-rest)<.061].sum()),
                     float(low),float(high),'return')
    if p[-1]>.38:return None
    stopped=end-events[-1].t-events[-1].duration
    # A long, bare gap after an audible release and a long note that
    # still rings into the cut are different kinds of uncertainty.
    # Neither is a reliable invitation to fill that space immediately.
    if (stopped>.28 and u>.51) or high>1.08:
        # A take edited in the middle of a longer rest. Use the first
        # supported pulse after the short tail of the acoustic forecast.
        mid=.02*np.searchsorted(evidence.cumsum(),.52)
        if mid<.205 or high<.56 or slope>3.5:return None
        target=max(floor,min(mid,.74))
        slots=np.arange(max(floor,target-.21),target+.213,.005)
        strength=bar(events,f,end+slots)
        j=np.argmax(.29*strength-abs(slots-target))
        wait=float(slots[j])
        return Entry(wait,floor,float(strength[j]),survival,
                 float(p[:-1][abs(m.GRID-wait)<.061].sum()),float(low),float(high),'rest')
    anchor=accent(events,f,end,floor)
    if anchor is not None and evidence[m.GRID.size:].sum()<.16 and (
            evidence[:-1][m.GRID<=anchor+.17].sum()>.69 and high>anchor-.03):
        return Entry(anchor,floor,1.,survival,float(p[:-1][abs(m.GRID-anchor)<.061].sum()),
                     float(low),float(high),'accent')
    confidence=.66 if style=='quick' else .80
    tail=.02*np.searchsorted(evidence.cumsum(),confidence)
    # A human can give a cut note room without skipping the next
    # recognisable arrival. Require some release on an uncertain edit.
    caution=max(.0,min(1.,(.47-u)/.19))
    space=(.036 if style=='quick' else .082)*caution
    if -12.<slope<-3.:space*=1.24
    floor=max(floor,space,tail-.145+caution*.047)
    # Search for a band of likely human attacks. Avoid the arbitrary
    # first bin at an edit. Single-file silence already counts as waiting.
    grid=np.arange(0.,1.161,.004)
    room=grid>=floor
    sigma=np.clip(.026+.047*typical,.031,.054)
    dev=(grid[:,None]-m.GRID)
    chance=np.exp(-.5*(dev/sigma)**2)@p[:-1]
    if not room.any() or np.max(chance[room])<.036:return None
    accents=bar(events,f,end+grid)
    flexible=np.clip((high-low)/.27,.15,1.)
    prefer=chance/(chance.max()+1.e-8)
    risk=np.interp(grid+.14,m.GRID,1.-evidence[:-1].cumsum())
    score=prefer+accents*(.36+flexible*.46)-.86*risk
    if style=='quick':score-=np.minimum(.21,.55*grid)
    i=np.argmax(np.where(room,score,-1.))
    if chance[i]<.052 and accents[i]<.61:return None
    return Entry(float(grid[i]),float(floor),float(accents[i]),float(survival),
                 float(p[:-1][abs(dev[i])<=.060001].sum()),float(low),float(high))

def select(old,entry):
    if entry is None:return old
    if entry.source=='return':return entry.wait
    if entry.source=='rest':
        if entry.wait<=old+.045:return old
        return min(old+.54,entry.wait)
    return min(old,entry.wait)

def observe(events,intent,end,release,style,source):
    f=intent.feel
    if (source is None or intent.strummed or getattr(intent,'cycle',None) or len(events)<6 or
        style not in ('natural','quick') or f.kind in ('free','unmetered') or f.reliable<.39):return None
    y,sr=source
    if sr<8000 or end>len(y)/sr+.0002:return None
    return evaluate(events,f,end,release,m.total(events),m.forecast(events,y,sr,end,m.weights(RESIDUAL)),
                     style,audio=rest_ear.listen(y,sr,end),slope=edge(y[:round(end*sr)],sr))
