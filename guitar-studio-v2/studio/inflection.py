"""Phase of the actual sustained notes, and where the hand accelerates.

A line can have the right median gap and still invert the question's
phrasing by starting with a rush and leaving only long notes for the answer.
Estimate a slow-moving rate field from independent inter-attack spans.
It constrains the flow, but does not supply a sequence of score positions.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

def anchored(events,f,t,earliest):
    if len(events)<7 or f.reliable<.58 or abs(f.motion)>.038 or f.kind!='steady':return t,False
    x=events[-30:]
    b=f.local
    z=np.asarray([g.t for g in x])
    if z[-1]-z[0]<3.25*b:return t,False
    p=(z-t)/b
    gap=np.diff(z,append=z[-1]+x[-1].duration)/b
    weight=np.clip(gap,.19,1.04)**.62*np.clip([g.gain for g in x],.38,1.72)**.3
    recency=np.exp((p-p[-1])/24.)
    weight*=recency
    for multiple in (1.,2.):
        u=np.exp(2j*np.pi*multiple*p)
        v=np.average(u,weights=weight)
        certainty=abs(v)
        if certainty<(.57 if multiple==1. else .62):continue
        # Confirm with a robust location. A note in the middle of a bend
        # is not a new downbeat and must not drag the first answer along.
        near=np.angle(u/v)/(2*np.pi*multiple)
        used=abs(near*b)<min(.079,b*.153/multiple+.014)
        if np.sum(used)<max(4,.49*len(events[-30:])):continue
        if not np.any(used[-4:]):continue
        u0=np.angle(v)/(2*np.pi*multiple)
        shift=(u0+np.average(near[used],weights=weight[used]))*b
        # Already anchored. Let the expressive player place the first note.
        if abs(shift)<min(.043,b*.075):return t,False
        candidate=t+shift
        if candidate<earliest-.022:candidate+=b/multiple
        if abs(candidate-t)>.81*b:continue
        return float(max(earliest,candidate)),True
    return t,False

def shape(d):
    w=d/d.sum()
    centers=np.cumsum(w)-.5*w
    positions=np.linspace(.0,1.,21)
    v=(centers[:,None]-positions[None,:])/.124
    heat=np.exp(-.5*v*v)*w[:,None]**.42
    return (np.log(d)@heat)/heat.sum(0).clip(1.e-6)

@dataclass(frozen=True)
class Arc:
    rate:np.ndarray
    contrast:float
    normal:float
    stable:float

    def develop(self,d,length,which):
        # Smoothly varying log-rate hints share the opening and direction,
        # leaving flow-generated detours, breaths and closing time intact.
        x=np.linspace(0.,1.,len(self.rate))
        y=np.exp(-self.rate)
        mass=np.r_[0.,np.cumsum(.5*(y[1:]+y[:-1]))]
        density=mass/mass[-1]
        progress=np.interp((np.arange(len(d))+.5)/len(d),density,x)
        hint=np.interp(progress,x,self.rate)
        random=np.log(d)
        centered=random-np.mean(random)
        amount=np.clip(self.contrast*.72+.36,.36,.87)
        if which%5==3:amount*=.54
        blend=hint*amount+centered*(1.-.72*amount)
        # A familiar opening weight leaves enough time for the hand to
        # arrive before the embellishments, without dictating the pitches.
        if self.stable>.42:
            target=np.log(self.normal*len(d)/length)
            blend[:2]+=.68*(target-blend[:2])
        out=np.exp(blend)
        return out*length/out.sum()

    def judge(self,delta):
        if len(delta)<3:return -1.32
        observed=shape(np.asarray(delta))
        change=np.diff(observed)
        difference=np.clip(abs(observed-self.rate),0.,1.46)
        value=-1.33*np.mean(difference)-.89*abs(np.mean(change[:10])-np.mean(np.diff(self.rate)[:10]))
        if self.stable>.42:
            first=np.asarray(delta[:min(3,len(delta))])
            value-=self.stable*np.mean(abs(np.log(first/self.normal)).clip(.0,1.5))
            value-=.7*(first[0]<.59*self.normal)
            # Lead with a recognisable beat. One decoration can follow a
            # strong pulse, but four evenly rushed changes are not swing.
            rel=np.cumsum(delta)[:5]/self.normal
            confidence=np.exp(-.5*((rel-np.rint(rel))/.112)**2)
            value+=self.stable*.85*float(confidence.mean())
        return float(value)

    def opening(self,d,minimum):
        if self.stable<.66 or self.normal<.32:return d
        out=d.copy()
        start=0.
        # Attract the strongest contacts to the heard phase only near
        # the opening. Continuous intermediate movement stays intact.
        times=np.cumsum(d)
        for i in range(min(5,len(d)-2)):
            goal=round(times[i]/self.normal)*self.normal
            if not .0<goal or goal-start<max(minimum*1.22,.41*self.normal):continue
            error=goal-times[i]
            if abs(error)>.321*self.normal:continue
            n=min(3,len(d)-1-i)
            reserve=out[i+1:i+n+1]-minimum
            transfer=np.clip(error*.93,minimum-out[i],.83*max(.0,reserve.sum()))
            out[i]+=transfer
            out[i+1:i+n+1]-=transfer*reserve/max(.00001,reserve.sum())
            start=goal
            times=np.cumsum(out)
        return out if abs(out.sum()-d.sum())<.0001 else d

def learn(events,intent):
    if (len(events)<9 or intent.strummed or intent.feel.reliable<.465
            or intent.support or intent.feel.kind=='unmetered'):return None
    d=np.diff([g.t for g in events])/intent.pulse
    d=d.clip(.103,4.)
    start=np.log(d[:min(len(d)//2,6)])
    width=np.median(abs(start-np.median(start)))
    normal=np.exp(np.median(start))
    rate=shape(d)
    delta=np.ptp(np.percentile(rate,[7,93]))
    if delta<.365 or np.std(np.log(d))<.21:return None
    stable=float(np.clip((.17-width)/.136,0.,1.)*min(1.,len(start)/5))
    contrast=float(np.clip(1.23*delta,.26,1.0))
    return Arc(rate,contrast,float(normal),stable)
