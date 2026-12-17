"""From one musical strum to the contacted strings in physical order.
Infer relative levels, inter-string speed, and release as a single draw.
"""
from dataclasses import replace
import numpy as np
from .strings import TUNING
from . import nuance

MODEL='rake_1'
def features(strings,up,gap,duration,accent,repeated):
    d=np.array(strings,dtype=int)[::-1 if up else 1]
    s,p=d.T;f=p-np.asarray(TUNING)[s]
    w=len(s)
    i=np.arange(w)
    pos=i/(w-1)
    skipped=np.abs(np.diff(s,prepend=s[0]))
    far=abs(s[-1]-s[0])
    angle=abs(s-s[0])/max(1,far)
    one=np.ones(w)
    direction=1.-2.*float(up)
    return np.c_[one,pos*2.-1.,(i==0),(i==w-1),angle,angle**2,
                 np.sin(np.pi*angle),s/2.5-1.,(p-57.)/18.,f/9.,(f==0),skipped*.67,
                 one*(w-4.)*.5,one*(far-3.)*.5,one*direction,one*float(repeated),
                 one*float(np.clip(np.log(gap/.35),-1.58,1.58)),
                 one*float(np.clip(np.log(duration/.28),-1.73,1.56)),
                 one*float(np.clip(duration/gap-.76,-.7,.79)),one*np.clip((accent-1.)*2.5,-1.8,1.7),
                 np.eye(6)[s]].astype('f')

def decode(raw,numbers):
    # First time coordinate predicts total milliseconds per crossed string.
    # Later coordinates are positive increments, so two strings never cross.
    distances=np.abs(np.diff(numbers))
    span=max(1,np.sum(distances))
    ms=7.1*span*np.exp(np.clip(.55*raw[0,0],-1.24,1.21))
    increments=distances*np.exp(np.clip(.71*raw[1:,0],-1.44,1.18))
    u=np.cumsum(np.r_[0.,increments])
    offsets=u/max(.01,u[-1])
    pressure=.59*(raw[:,1]-raw[:,1].mean())
    released=.34*(raw[:,2]-np.median(raw[:,2]))
    return float(ms*.001),offsets,pressure,released

def perform(notes,events,intent,rng):
    swings=[g.spread for g in events if g.up is not None and .006<=g.spread<=.097]
    widths=[max(1,g.strings[-1][0]-g.strings[0][0]) for g in events if g.up is not None and .006<=g.spread<=.097]
    pace=np.median(np.asarray(swings)/np.asarray(widths)) if swings else .0071
    adapt=float(np.clip(len(swings)*.09,.0,.68))
    inputs={}
    drawn={}
    # Draw in score order, then solve independent sweeps together.
    for i,g in enumerate(notes):
        w=len(g.strings)
        if w<2:continue
        gap=notes[i+1].t-g.t if i+1<len(notes) else max(g.duration,.212)
        adjacent=i>0 and g.strings==notes[i-1].strings
        x=features(g.strings,bool(g.up),gap,g.duration,g.gain,adjacent)
        inputs.setdefault(w,[]).append((i,x,rng.standard_normal((w,3))))
    for items in inputs.values():
        ids,x,noise=zip(*items)
        values=nuance.perform(np.stack(x),np.stack(noise),nuance.weights(MODEL),steps=5)
        drawn.update(zip(ids,values))
    output=[]
    for i,g in enumerate(notes):
        w=len(g.strings)
        if w==1:
            output.append(g)
            continue
        gap=notes[i+1].t-g.t if i+1<len(notes) else max(g.duration,.212)
        direction=bool(g.up)
        order=np.arange(w)[::-1 if direction else 1]
        numbers=np.array([s for s,p in g.strings])[order]
        z=drawn[i]
        spread,phase,pressure,delta=decode(z,numbers)
        base=pace*abs(numbers[-1]-numbers[0])
        if w==2 and g.up is None:
            # A simultaneous double stop may be pinched with two fingers.
            spread=.68*g.spread+.32*min(.016,spread)
            lo=.002
        else:
            style=.62*base+.38*g.spread
            spread=spread*(1.-adapt)+style*adapt
            lo=.0026*(w-1)
        spread=float(np.clip(spread,lo,min(.077,.49*g.duration,.39*gap)))
        # Respect a string the player brushes lightly without dropping it.
        gain=np.exp(np.clip(pressure*.77,-1.15,.66))
        gain=gain/np.sqrt(np.mean(gain**2))
        velocity=np.clip(gain[order],.29,1.74)
        offsets=phase[order]*spread
        hold=np.asarray(g.string_hold or ((g.duration,)*w))
        # Longer let-ring values and early stops are hand decisions. Use
        # residual release scatter only on strings free to damp earlier.
        variable=(hold>=.81*g.duration)&(hold<=1.05*g.duration)
        shift=np.exp(np.clip(delta[order]*.42,-.238,.052))
        duration=np.minimum(hold,g.duration*shift)
        hold=np.where(variable,np.maximum(duration,np.minimum(hold,offsets+.038)),hold)
        output.append(replace(g,spread=spread,dynamics=tuple(map(float,velocity)),
                        string_hold=tuple(map(float,hold)),offsets=tuple(map(float,offsets))))
    return output
