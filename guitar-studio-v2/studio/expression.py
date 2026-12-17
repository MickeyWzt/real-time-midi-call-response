"""Adapt a predicted musical destination to a physical guitar movement."""
from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks
from .motion import motion,shape,KNOTS
from .strings import TUNING

def characteristics(events):
    deep=[];period=[];sign=[];height=[]
    for g in events:
        for _,pts in g.pitch_paths:
            if len(pts)<8:continue
            t,z=np.array(pts).T
            low,high=np.percentile(z,[9,91])
            if g.articulation=='vibrato-like':
                deep.append(high-low)
                peaks=find_peaks(z,prominence=.102,distance=max(3,int(.083/max(.002,np.median(np.diff(t))))))[0]
                if len(peaks)>1:period.extend(np.diff(t[peaks]))
            if g.articulation=='bend-like':
                d=round(np.clip(high-low,.55,2.3))
                sign.append(-1 if np.median(z[-6:])<np.median(z[:5])-.53 else 1)
                height.append(d)
    median=lambda a:float(np.median(a)) if len(a) else None
    return median(deep),median(period),median(sign),median(height)

def suitable_bend(fingers,amount,preferred,fretting):
    """Start below a target note so a bend resolves to the actual harmony."""
    s,p=fingers[0]
    n=round(amount or 1.)
    release=bool(preferred is not None and preferred<0.)
    candidates=[]
    for i,open_p in enumerate(TUNING):
        for width in set([n,1]):
            for up in [True,False]:
                base=p-width if up else p
                pos=base-open_p
                if not 1<=pos<=22 or (width>=2 and (pos<3 or i<2)):continue
                avoid=(up==release)
                penalty=abs(fretting-pos)*.14+abs(s-i)*.81+2.07*avoid+2.18*(n!=width)+.35*(pos<3)
                if i<2:penalty+=1.95
                candidates.append((penalty,i,base,width if up else -width))
    if not candidates:return fingers,0
    _,s,p,width=min(candidates)
    return ((s,p),),width

def cyclic(kind,s,p,length,key,hand,rng):
    """Return actual new contacts (relative time, pitch, action, strength).
    A trill has one pluck and several new left-hand contacts. Tremolo has
    repeated right-hand attacks at the same pitch.
    """
    a=shape(kind,s,p,0.,rng)
    count=1;times=[0.]
    trill=kind=='trill'
    rate=a.width
    if trill:
        up=[v for v in [1,2,3] if p+v<=TUNING[s]+22 and key.weights[(p+v)%12]>.39]
        if not up:return ()
        size=min(up,key=lambda d:abs(a.travel-d)-.18*key.weights[(p+d)%12])
    else:
        size=0
    while times[-1]<length-.047:
        if trill:
            phase=np.clip(a.asymmetry,.37,.60)
            span=rate*(phase if count%2==0 else 1-phase)
            if count==1:span=float(np.clip(length*.31,.119,.207))
        else:span=rate
        span*=np.clip(rng.normal(1,min(.091,a.irregular*.76)),.82,1.21)
        t=times[-1]+max(.061,float(span))
        if t>length-.052:break
        times.append(t);count+=1
    if trill and len(times)%2==0:times.pop()
    if len(times)<3:return ()
    result=[]
    for i,t in enumerate(times):
        level=10.**(np.interp(t/length,KNOTS,a.level)/23.)
        level=float(np.clip(level,.61,1.27))
        if trill:
            role='pick' if not i else 'hammer' if i%2 else 'pull-off'
            gain=.88 if i else 1.
        else:
            role='tremolo'
            gain=.92 if i%2 else 1.02
        result.append((float(t),int(p+size*(i%2)),role,float(gain*level)))
    return tuple(result)

def paths(kind,s,p,length,rng,delta=0,details=(None,None,None,None)):
    depth,period=details[:2]
    if kind=='bend':return motion(kind,s,p,length,rng,delta=delta)
    if kind=='slide':return motion(kind,s,p,length,rng,delta=delta)
    if kind=='vibrato':
        mode='slow' if period and period>.57 and length>1. else 'vibrato'
        return motion(mode,s,p,length,rng,depth=depth,period=period)
    if kind in ('hammer','pull-off'):
        return ((int(s),((.0,.051 if kind=='hammer' else -.032),(.014,0.),(length,.0))),),()
    return (),()
