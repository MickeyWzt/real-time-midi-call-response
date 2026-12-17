"""Follow the player's distribution of motion without copying its timing."""
import numpy as np
from dataclasses import replace
from . import handprint as predictor

def forecast(grid,points,offset):
    stamps=[p for p in points if not p.muted and p.strings and offset+.17<p.t<offset+len(grid)*.01-.142]
    if len(stamps)<6:return ()
    x=predictor.features(grid,np.array([q.t-offset for q in stamps]),np.array([q.strings for q in stamps],'f'))
    if x is None:return ()
    estimate=predictor.predict(x[None])[0].reshape(-1,3)
    # Use only validated dimensions of the distribution.
    out=np.sort(estimate[[0,1,3]],axis=1)
    return tuple(tuple(map(float,row)) for row in out)

def widths(steps,measure,thumb):
    if not measure:return steps
    active=np.array([step.motion and step.motion.kind>=4 for step in steps],bool)
    if active.sum()<3:return steps
    current=np.array([s.motion.width if s.motion else .0 for s in steps])
    width=np.clip(measure[2],1.93,5.83)
    observed=np.percentile(current[active],[20,50,80])
    def change(s):
        if not s.motion or s.motion.kind<4:return s
        m=s.motion
        weight=.81 if thumb else 1.04
        mid=width[1]-observed[1]
        move=np.interp(m.width,observed,width-observed)
        scale=np.clip(.32*mid+.68*move,-.89,.65)
        result=float(np.clip(m.width+weight*scale,1.95,5.9))
        return replace(s,motion=replace(m,width=result))
    return tuple(change(v) for v in steps)

def difference(g):
    return g.multi and not g.pitch_paths and not g.contacts and not g.fret_lift

def humanize(notes,spec,measured,thumb):
    if not measured:return notes
    index=[i for i,g in enumerate(notes) if difference(g) and len(g.offsets) and g.string_hold]
    if len(index)<4:return notes
    spread=np.array([np.ptp(notes[j].offsets) for j in index])
    held=np.array([np.ptp(notes[j].string_hold) for j in index])
    def adaptive(values,target):
        past=np.percentile(values,[20,50,80])
        gap=target-past
        return np.interp(values,past,gap)
    adjust=adaptive(spread,np.clip(np.asarray(measured[0])*.001,.003,.068))
    separation=np.clip(np.asarray(measured[1])*.001,.013,.262)
    shift=adaptive(held,separation)
    out=list(notes)
    # Fit the right-hand travel before enforcing the contact with the
    # next finger. A continuing neighbour may ring past an open string.
    for j,move,s in zip(index,adjust,spread):
        g=notes[j]
        if s<.001:continue
        v=np.asarray(g.offsets)
        amount=.83 if thumb else .58
        factor=np.clip(1.+amount*move/s,.55,1.36)
        factor=min(factor,np.min((np.asarray(g.string_hold)-.033)/np.maximum(.0001,v)))
        v=v*max(.39,factor)
        out[j]=replace(g,spread=float(np.ptp(v)),offsets=tuple(map(float,v)))
    following=[10.+out[-1].t]*6
    adjust=dict(zip(index,shift))
    for j in range(len(out)-1,-1,-1):
        g=out[j]
        offsets=g.offsets or (0.,)*len(g.strings)
        cap=np.array([following[s] for s,p in g.strings])-g.t
        for (s,p),dt in zip(g.strings,offsets):following[s]=g.t+dt
        if not g.string_hold:continue
        h=np.asarray(g.string_hold)
        floor=np.minimum(cap,np.asarray(offsets)+.046)
        if j in adjust:
            # Short muted forms are not an invitation to hold through a
            # new shape just to widen the distribution.
            if j+1<len(out):
                if spec[j].group!=spec[j+1].group:cap=cap.clip(max=out[j+1].t-g.t)
                if spec[j].following<spec[j].duration-.034:
                    cap=cap.clip(max=spec[j].following+.004)
            if thumb and spec[j].place.voice!='high':floor[0]=max(floor[0],h[0]*.95)
            duration=max(.058,np.quantile(h,.76))
            if np.ptp(h)>.002:
                amount=adjust[j]
                # Keep some of the pressure-varying prediction in each
                # stroke. The estimate is an expectation for another
                # passage. It does not determine individual durations.
                diff=np.clip(.69*amount,-.31*np.ptp(h),min(.061,.42*duration))
                where=(h-np.max(h))/np.ptp(h)
                h=h+where*diff
        h=np.minimum(cap,np.maximum(h,floor))
        if not np.array_equal(h,g.string_hold):
            out[j]=replace(g,string_hold=tuple(map(float,h)),duration=float(max(h)))
    return out
