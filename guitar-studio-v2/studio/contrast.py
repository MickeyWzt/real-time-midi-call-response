"""Match a player's range and pick brightness without transferring a trace."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import signal,ndimage
from .features import mono

R=24000
S=120
LEVELS=[3,15,29,50,72,87,95,98.7,99.85]
DIFF=np.float32(np.log(10.)/20.)
@dataclass(frozen=True)
class Span:
    loudness:tuple=()
    bite:tuple=()
    active:float=.0
    samples:int=0

@lru_cache(10)
def filters(sr):
    return signal.butter(1,1280.,fs=sr,output='sos').astype('f')

def trace(x,sr):
    y=mono(x)
    spacing=max(1,sr//200)
    n=len(y)//spacing
    if n<70:return None
    y=y[:n*spacing]
    low=signal.sosfilt(filters(sr),y)
    top=y-low
    def rms(a):
        block=(a.reshape(n,spacing)**2).mean(-1)
        return np.maximum(.0,ndimage.gaussian_filter1d(block,1.62,mode='nearest'))
    a,b=rms(y),rms(top)
    volume=10.*np.log10(a+1.e-12)
    edge=10.*np.log10(b+1.e-12)-volume
    return volume,edge,spacing

def capture(x,sr):
    obs=trace(x,sr)
    return fit(obs) if obs else Span()

def fit(obs):
    v,e,_=obs
    top=float(np.percentile(v,95.))
    above=v>top-32.
    ix=np.flatnonzero(above)
    if len(ix)<65 or top<-72.:return Span()
    # Exclude unplugged time and final fades. Respiration within
    # the phrase still contributes to the dynamic estimate.
    ix=np.arange(ix[0],ix[-1]+1)
    use=ix[v[ix]>top-36.]
    if len(use)<65:return Span()
    q=np.percentile(v[use],LEVELS)
    b=[]
    for value in q:
        weight=np.exp(-.5*((v[use]-value)/2.47)**2)
        b.append(float(np.average(e[use].clip(-29.,-.12),weights=weight)))
    return Span(tuple(map(float,q-q[5])),tuple(b),len(use)/len(ix),len(use))

def adjustment(obs,source,strength=.85,color=.39):
    target=fit(obs)
    if not source.loudness or not target.loudness:return None
    volume,e,step=obs
    t=np.asarray(target.loudness)
    relation=np.asarray(source.loudness)-t
    # Keep relative ordering and leave enough headroom for new
    # accents. No compression based on a single anomalous pluck.
    low=np.minimum(np.r_[t[1:]-t[:-1],7.],6.)
    raw=np.clip(relation,[-2.,-1.7,-1.45,-1.,-.69,0,-2.,-3.,-3.8],
                     [3.8,4.2,3.4,2.45,1.37,0,1.26,1.25,1.66])
    for j in range(6,len(raw)):raw[j]=max(raw[j],raw[j-1]-.71*low[j-1])
    for j in range(4,-1,-1):raw[j]=min(raw[j],raw[j+1]+.71*low[j])
    shade=(np.asarray(source.bite)-np.asarray(target.bite)).clip(-4.81,4.81)
    high=float(np.percentile(volume,95.))
    valid=volume[volume>high-36.]
    if not len(valid):return None
    rel=volume-np.percentile(valid,87.)
    confidence=min(1.,source.samples/631.,target.samples/621.)
    confidence*=np.clip(1.18-1.88*abs(source.active-target.active),.44,1.)
    edge=np.interp(rel,t,shade)
    edge*=np.clip((rel+37.)/13.,.0,1.)*confidence*color
    shape=np.interp(rel,t,raw)
    protect=np.clip((rel+36.)/11.,.0,1.)
    # Short look-ahead so a heavy onset is controlled from the first
    # touch. Keep a fast dynamic change smooth at sample rate.
    crest=ndimage.maximum_filter1d(rel,7,origin=-2,mode='nearest')
    difference=np.minimum(0.,np.interp(crest,t,raw)-shape)
    shape=shape+.63*difference*np.clip((crest+5.)/6.,.0,1.)
    shape=ndimage.gaussian_filter1d(shape*protect,2.74,mode='nearest')*confidence*strength
    edge=ndimage.gaussian_filter1d(edge,3.95,mode='nearest')
    return shape,edge,step

def apply(x,sr,source,strength=.85,color=.39,detail=None):
    if not source.loudness:return x
    values=trace(x,sr)
    if values is None:return x
    control=adjustment(values,source,strength,color)
    if control is None:return x
    power,tilt,step=control
    if detail is not None:detail.update(attenuation_db=round(float(power.min()),3),
            lift_db=round(float(power.max()),3),brightness_db=round(float(tilt.mean()),3))
    times=np.arange(len(x))
    centers=(np.arange(len(tilt))+.5)*step
    def expand(z):
        a=np.interp(times,centers,z).astype('f')
        return a if x.ndim==1 else a[:,None]
    volume=np.exp(expand(power)*DIFF)
    if not color:return x*volume
    y=x-signal.sosfilt(filters(sr),x,axis=0)
    a=np.expm1(expand(tilt)*DIFF)
    return (x+y*a)*volume
