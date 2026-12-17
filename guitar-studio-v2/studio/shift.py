"""A coordinated pitch move within an established right-hand figure.

Use repeated contacts or a single continuous move of multiple voices.
"""
from dataclasses import replace
import numpy as np
from scipy import signal
from .features import mono
from .strings import TUNING

def peaks(x,sr,t):
    k=round(sr*t)
    n=round(sr*.080)
    if k<0 or k+n>len(x):return None
    y=x[k:k+n]
    size=int(2**np.ceil(np.log2(sr*.46)))
    a=abs(np.fft.rfft(y*np.hanning(n),size))
    ids=signal.find_peaks(a,distance=max(1,round(17.*size/sr)))[0]
    ids=ids[(ids>185.*size/sr)&(ids<2940.*size/sr)]
    if not ids.size:return None
    ids=ids[np.argsort(-a[ids])[:13]]
    ids=ids[a[ids]>=.117*a[ids[0]]]
    p=69.+12.*np.log2(ids*sr/(440.*size))
    return p,np.sqrt(a[ids]/a[ids[0]])

def movement(x,sr,t,dt):
    first=peaks(x,sr,t+.019)
    after=peaks(x,sr,t+dt+.039)
    if first is None or after is None:return None
    p,a=first;q,b=after
    if len(p)<2 or len(q)<2:return None
    distances=q[None,:]-p[:,None]
    r=np.arange(-3,4,dtype='f')
    z=np.exp(-.5*((distances[None,:,:]-r[:,None,None])/.224)**2)*np.sqrt(a[:,None]*b[None,:])
    support=z.max(2)
    fit=support.sum(1)
    best=int(fit.argmax())
    independently=int(np.sum(support[best]>.334))
    if best==3 or independently<2 or fit[best]<1.05 or fit[best]<1.11*fit[3]:return None
    return int(r[best]),float(fit[best]/np.sqrt(len(p)*len(q))),independently

def detect(cycle,x,sr):
    s=cycle.places
    if len(s)<3:return ()
    y=mono(x)
    out=[]
    for j,(a,b) in enumerate(zip(s,s[1:])):
        gap=b.offset-a.offset
        if (a.voice=='brush' or b.voice=='brush' or b.repeats<2 or a.repeats<2
            or not .079<gap<.212 or a.width<.31 or a.voice=='low'):continue
        start=a.offset+cycle.origin
        observations=[]
        for t in np.arange(max(0.,start),len(y)/sr,cycle.period)[-6:]:
            result=movement(y,sr,t,gap)
            if result:observations.append(result)
        if len(observations)<2:continue
        delta,stats=max(((v,[r for r in observations if r[0]==v]) for v in range(-3,4)),key=lambda v:len(v[1]))
        if len(stats)<2 or len(stats)<.66*len(observations):continue
        if np.mean([v[2] for v in stats])<2.45 or max(v[1] for v in stats)<.199:continue
        out.append((j,delta,float(gap),len(stats)))
    return tuple(out)

def apply(cycle,x,sr):
    linked=detect(cycle,x,sr)
    if not linked:return replace(cycle,approach=single_contact(cycle,x,sr))
    s=list(cycle.places)
    for j,delta,gap,n in reversed(linked):
        a=s[j];b=s[j+1]
        if b.slide:continue
        s[j]=replace(a,slide=delta,arrival=gap,low=max(a.low,b.low+gap),
                     high=max(a.high,b.high+gap),gain=.86*a.gain+.14*b.gain)
        s.pop(j+1)
    return replace(cycle,places=tuple(s)) if len(s)>=2 else cycle

def paths(grip,distance,arrival,length,offsets):
    # Independent finger contact offsets but a single coordinated wrist.
    t0=max(.027,arrival-.060)
    t1=min(length-.024,arrival+.028)
    if t1-t0<.035:return ()
    curves=[]
    for k,(string,pitch) in enumerate(grip):
        x=np.linspace(.0,1.,13)
        y=distance*(x*x*(3-2*x)-1.)
        times=t0+(t1-t0)*x-offsets[k]
        good=times>.008
        points=((.0,float(-distance)),)+tuple((float(t),float(v)) for t,v in zip(times[good],y[good]))
        curves.append((string,points))
    return tuple(curves)

def transient_shift(x,sr,t,available):
    """Two voices must move together and settle without re-picking.

    Count only independent fundamentals, not an octave stack or two
    harmonics of one wound string. An intermediate peak must appear
    between the two fret centres. Ignore an abrupt replacement chord.
    """
    if t<-.022 or available<.269:return ()
    t=max(.0,t)
    first=peaks(x,sr,t+.016)
    if first is None:return ()
    p,a=first
    if len(p)<3:return ()
    moments=np.arange(.022,min(.239,available-.086),.020)
    if len(moments)<7:return ()
    end=peaks(x,sr,t+moments[-2])
    if end is None:return ()
    # Most steady chords do not move. Reject these with a single
    # endpoint comparison before taking the trajectory measurements.
    q,b=end
    diff=q[None,:]-p[:,None]
    weight=np.sqrt(a[:,None]*b[None,:])
    support=np.exp(-.5*((diff[None]-np.arange(-2,3)[:,None,None])/.263)**2)*weight
    total=support.max(-1).sum(1)
    if total.max()<.98 or total[2]>=total.max()*.965:return ()
    frames=[end if i+2==len(moments) else peaks(x,sr,t+u) for i,u in enumerate(moments)]
    if any(r is None for r in frames):return ()
    motion=[]
    for q,b in frames:
        diff=q[None,:]-p[:,None]
        k=np.arange(-2,3)[:,None,None]
        strength=np.exp(-.5*((diff[None]-k)/.243)**2)*np.sqrt(a[:,None]*b[None,:])
        motion.append(strength.max(-1))
    power=np.asarray(motion)
    support=power[-3:].mean(0)
    fit=support.sum(1)
    index=int(np.argmax(fit))
    d=index-2
    if (not d or fit[index]<1.26 or fit[index]<1.22*fit[2]
        or (support[index]>.267).sum()<3):return ()
    candidates=np.flatnonzero((support[index]>.23)&(p<79.)&(p>44.)&(a>=.42))
    if len(candidates)<2:return ()
    ordered=sorted(candidates,key=lambda j:p[j])
    chosen=[]
    for j in ordered:
        if all(abs(p[j]-p[k])>1.80 and
               abs(2.**((p[j]-p[k])/12)-round(2.**((p[j]-p[k])/12)))>.062 for k in chosen):
            chosen.append(j)
    if len(chosen)<2:return ()
    if min(p[chosen])>70.:return ()
    # A genuine pitch movement takes energy away from the original
    # fret. Reject a second stationary chord layered over the first.
    u=power[:,index,chosen].sum(1)
    v=power[:,2,chosen].sum(1)
    if v[0]<.71 or u[0]>.55*v[0] or v[-1]>u[-1]*.54:return ()
    # A new hard broadband attack between the two frames is a
    # rearticulation. Vanishing pitch with no audible landing is
    # insufficient evidence for an expressive change to the next grip.
    y=x[round(t*sr):round((t+.255)*sr)]
    w=max(2,round(sr*.005))
    def energy(a):
        return np.sqrt((a[:len(a)//w*w].reshape(-1,w)**2).mean(1)+1.e-14)
    on=energy(np.diff(y,2))
    volume=energy(y)
    if len(on)<46:return ()
    if (np.median(volume[31:47])<.156*max(volume[:14]) or
        max(on[13:40]/(on[9:36]+.22*max(on[:11])))>3.54):return ()
    near=np.nonzero((u>=.82*v)&(u>.38))[0]
    if not len(near) or near[0]<1:return ()
    cross=near[0]
    through=0
    for q,b in frames[max(0,cross-2):cross+2]:
        center=(q[None]-p[chosen,None])/d
        relative=np.sqrt(b[None,:]*a[chosen,None])
        through=max(through,int(np.sum(np.any((center>.205)&(center<.795)&(relative>.42),axis=1))))
    if not through:return ()
    arrival=float(np.clip(moments[cross]+.049,.074,.181))
    return int(d),arrival,len(chosen),round(float(fit[index]),3)

def single_contact(cycle,x,sr):
    if cycle.thumb or len(cycle.places)<3 or cycle.period<1.16:return ()
    if any(a.slide for a in cycle.places):return ()
    y=mono(x)
    found=[]
    for j,p in enumerate(cycle.places):
        gap=cycle.advance(j)
        if p.voice not in ('both','high') or p.gain<.68 or gap<.269:continue
        if p.certainty<.49 and p.repeats<2:continue
        for t in np.arange(cycle.origin+p.offset,len(y)/sr,cycle.period)[-5:]:
            if t<-.022 or t+.285>len(y)/sr:continue
            obs=transient_shift(y,sr,t,min(gap,len(y)/sr-t))
            if obs:found.append((j,*obs))
    if not found:return ()
    return max(found,key=lambda item:item[-2]*.59+item[-1])

def entrance(prepared,spec,cycle):
    if not cycle.approach:return prepared
    j,distance,arrival,number,_=cycle.approach
    # Echo the inflection once when the hand actually changes position.
    # Keep the low string anchored on a partial upper-voice slide.
    pool=[]
    for k,(g,v) in enumerate(zip(prepared,spec)):
        if (not g.multi or not v.entry or k+1==len(spec) or v.phase!=j
            or v.following<arrival+.093 or g.duration<arrival+.087):continue
        active=[i for i,(s,p) in enumerate(g.strings)
             if p>TUNING[s] and 1<=p-TUNING[s]-distance<=20 and g.string_hold[i]>arrival+.041]
        if len(active)<2:continue
        selected=active[-min(4,number):]
        if not all(b-a==1 for a,b in zip(selected,selected[1:])):continue
        if selected[0] and any(s>=2 and p>TUNING[s] and i not in active
                     for i,(s,p) in enumerate(g.strings[:selected[0]])):continue
        shifts=[(p-TUNING[s]-(distance if i in selected else 0)) for i,(s,p) in enumerate(g.strings) if p>TUNING[s]]
        if max(shifts)-min(shifts)>4:continue
        score=.31*g.gain+(.29 if k else .0)-.06*k+(.24 if v.place.gain>1. else .0)
        pool.append((score,k,selected))
    if pool:
        _,k,ids=max(pool)
        g=prepared[k]
        points=paths(tuple(g.strings[i] for i in ids),distance,arrival,
                   min(g.string_hold[i] for i in ids),tuple(g.offsets[i] for i in ids))
        if points:
            prepared[k]=replace(g,articulation='moving-chord',pitch_paths=points)
    return prepared
