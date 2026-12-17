"""Coordinate phrase shapes with recurring bass notes, fingers and harmonic goals."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import trajectory

MODEL='arc_2'
K=trajectory.K
X=(np.arange(K)+.5)/K

@dataclass(frozen=True)
class Arc:
    line:np.ndarray
    pulse:np.ndarray
    body:np.ndarray
    emphasis:np.ndarray
    span:np.ndarray
    end:np.ndarray
    strength:float
    def at(self,phase):
        t=np.clip(phase*K-.5,0.,K-1.)
        j=np.floor(t).astype(int)
        i=np.arange(len(j))
        f=t-j
        return tuple(a[i,j]*(1.-f)+a[i,np.minimum(K-1,j+1)]*f for a in (
            self.line,self.pulse,self.body,self.emphasis))
    def grade(self,k,seq,pedal):
        if len(seq)<4:return .0
        x=np.array([m.pos for m in seq],float)
        x/=max(1.,x[-1])
        pitches=np.asarray([m.pitch for m in seq])
        line=np.interp(x,X,self.line[k])
        weight=np.asarray([.28 if m.stroke else 1. for m in seq])
        if pedal is not None:weight=np.where(pitches==pedal,weight*.21,weight)
        delta=np.average(np.minimum(abs(pitches-line),10.),weights=weight)
        target=self.span[k]
        depth=np.ptp(pitches)
        shape=-.116*delta-.042*max(.0,depth-target-5.)
        shape-=.114*max(.0,.82*target-depth)
        return float(shape*self.strength)
    def report(self,j):
        return dict(model=MODEL,pitch_curve=np.round(self.line[j],2).tolist(),
                    spacing_ratio=np.round(np.exp(self.pulse[j]),3).tolist(),
                    dynamic_change=np.round(self.emphasis[j],3).tolist(),
                    span=round(float(self.span[j]),2))

def develop(events,intent,ctx,paths,beats,density,seed,base,lower,upper):
    rng=np.random.default_rng([int(seed),ctx.count,913747])
    z,center=trajectory.plans(events,intent,ctx,paths,beats,density,rng,name=MODEL)
    # Unsuitable excursions are projected into the actual available positions.
    # The realization may pass through other notes and will resolve to a
    # reachable tone in the current harmonic field.
    raw=z[:,:K]
    low,high,arrival=z[:,-3:].T
    reach=np.clip(high-low,2.,20.)
    pedal=intent.pedal
    common=np.clip(intent.span,4.,16.)
    target=np.clip(.32*reach+.53*common+2.,4.8,16.5)
    if pedal is not None:target=np.clip(.38*reach+.68*common,5.6,15.)
    if intent.strummed:target=np.clip(target,4.,10.)
    base=float(base)
    offset=np.clip(np.mean(raw,1),-4.8,5.1)
    contrast=raw-np.mean(raw,1,keepdims=True)
    width=np.maximum(np.ptp(raw,axis=1),2.7)
    shape=contrast*(np.clip(target/width,.43,2.5))[:,None]
    line=base+.59*offset[:,None]+shape
    if pedal is not None and pedal+6<=upper and pedal<=base+3.:
        # Keep the ringing bass available below the melody. The high point
        # can occur early, late, or disappear in quieter variations.
        offset=(pedal+target-line.max(1))
        line=line+np.clip(offset,-5.,10.)[:,None]
        line=np.maximum(pedal+.7,line)
    line=np.clip(line,lower,upper)
    end=np.clip(base+np.clip(arrival*.71,-7.4,8.3),lower,upper)
    pulse=np.clip(z[:,K:2*K],-.72,.74)
    pulse-=np.mean(pulse,1,keepdims=True)
    body=np.clip(z[:,2*K:3*K]/3.6,0.,1.)
    emphasis=np.clip(z[:,3*K:4*K],-.55,.56)
    emphasis-=np.mean(emphasis,axis=1,keepdims=True)
    strength=.52 if len(events)<3 else .93
    if intent.support:strength=.38
    return Arc(line,pulse,body,emphasis,target,end,strength)
