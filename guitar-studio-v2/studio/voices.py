"""Transient, release and string-group evidence in a short listening window.

A muted contact, a bass pickup and the rest of a brushed chord are different
actions. The voice trace is independent of the chord name, fret assignment
and the choice of response. It cannot emit pitched notes by itself.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import signal,ndimage
from scipy.special import expit
from .context_ear import context_ear
from .features import features,spectrum,mono

MODEL='voices_1'
@dataclass(frozen=True)
class Touchpoint:
    t:float
    bass:float
    fingers:float
    together:float
    sweep:float
    gain:float
    lower:float
    upper:float
    up:float
    spread:float
    evidence:float
    index:int
    muted:bool=False
    bridge:float=0.
    attack:tuple=()
    character:tuple=()
    strings:tuple=()
    harmonics:tuple=()

    def public(self):
        return dict(t=round(self.t,4),bass=round(self.bass,3),treble=round(self.fingers,3),
                paired=round(self.together,3),broad=round(self.sweep,3),accent=round(self.gain,3),
                lower_s=round(self.lower,3),upper_s=round(self.upper,3),confidence=round(self.evidence,3),
                muted=bool(self.muted),event=int(self.index),to_next=round(self.bridge,3),
                excitation=[round(float(a),3) for a in self.attack])

def probabilities(grid):
    return expit(context_ear(MODEL).logits(features(grid)))

def release_level(energy,peak):
    """Look behind the following transient, including a chopped upper chord.

    Energy can briefly rebound on a squeak or the next slow downstroke. A
    sustained decline tells us more about a deliberate rest than the last
    frame above a gate. Return the descent time and continuous tone strength.
    """
    if len(energy)<12 or peak<.025:return 0.,0.
    relative=energy/max(.0001,peak)
    q=np.percentile(relative[max(4,len(relative)//2):-2],17)
    end=float(np.clip((q-.156)/.206,0.,1.))
    if q>=.224:return 0.,end
    down=relative<.236
    at=np.flatnonzero(down[:-3]&down[1:-2]&down[2:-1]&down[3:])
    at=at[at>=6]
    if not len(at):return 0.,end
    k=int(at[0])
    # Require that it remains quiet. A strong room mode beating against a
    # neighbouring string is different from the left hand lifting off.
    if np.mean(relative[k:-2]>.32)>.18:return 0.,end
    prior=np.flatnonzero(relative[max(0,k-9):k]>.405)
    if len(prior):k=max(0,k-9)+int(prior[-1])+2
    return .01*k,end

def gather(grid,base,events,taps=(),first=0):
    if len(grid)<25:return ()
    p=probabilities(grid)
    energy=np.linalg.norm(grid[:,0],axis=1)
    ref=max(1.e-6,np.percentile(energy,94))
    level=ndimage.gaussian_filter1d(energy/ref,1.04)
    candidates=signal.find_peaks(np.r_[0.,p[:,0],0.],distance=7,height=.14)[0]-1
    known=[(round((g.t-base)*100.),i+first,g) for i,g in enumerate(events)
           if 0<=round((g.t-base)*100.)<len(p)-1]
    if not known:return ()
    times=np.array([k for k,i,g in known])
    a=[]
    for k,index,g in known:
        near=candidates[np.abs(candidates-k)<6]
        at=int(near[np.argmax(p[near,0]-.039*abs(near-k))]) if len(near) else k
        a.append((k,at,index,g,None))
    for h in taps:
        k=round((h.at-base)*100.)
        if 0<=k<len(p)-3 and abs(times-k).min()>=7:a.append((k,k,-1,None,h))
    for k in candidates:
        # A weak label between two well played notes is never promoted
        # solely for occupying a convenient subdivision.
        if k<4 or k+6>=len(p) or min(abs(k-i[0]) for i in a)<8:continue
        if k>times[-1]+round(min(.24,known[-1][2].duration)*100.):continue
        if p[k,0]<.35:continue
        support=p[k:k+5,6:12].max()
        if support<.205:continue
        if np.max(level[k:k+7])<.093:continue
        a.append((int(k),int(k),-1,None,None))
    a.sort(key=lambda v:v[0])
    from . import touchmap,accent,position
    stamps=[int(.54*k+.46*h+.5) for k,h,*_ in a]
    if not stamps:return ()
    energy_map,stroke=touchmap.listen(grid,stamps,observe=True)
    descriptors=accent.observation(stroke,accent.measure(energy,stamps))
    registers=position.keys(grid,stamps)
    out=[]
    for j,(k,h,index,g,tap) in enumerate(a):
        stamp=g.t if g else tap.at if tap else base+h*.01
        peak=p[max(0,h-1):h+3].max(0)
        power=level[max(k-1,0):k+10].max()
        body=level[k+3:k+13]
        amp=float(np.mean(body)) if len(body) else float(power)
        next_on=a[j+1][0] if j+1<len(a) else len(p)
        gap=float(max(6,next_on-k))*.01
        length=min(168,next_on-k)
        stop=min(len(p),k+max(7,length))
        ring=p[k:stop,18:20]
        presence=np.mean(ring[2:15],0) if len(ring)>3 else ring.mean(0)
        alt=p[max(0,h-2):h+6,6:12].max(0)
        thump=max(peak[1],alt[:3].max());nail=max(peak[2],alt[3:].max())
        broad=float(peak[4]);multi=float(peak[3])
        play=float(peak[0])
        direction=float(peak[5])
        spread=.018
        velocity=float(np.clip((power/.70)**.60,.11,1.6))
        if g:
            # Partial chord labels have higher specificity on soft offbeats
            # than a learned string index from the main mic alone.
            low=int(min(g.notes)<=54);high=int(max(g.notes)>54)
            f=.58*float(g.confidence)+.14
            if len(g.strings)>3:f*=.52
            thump=(1.-f)*thump+f*low;nail=(1.-f)*nail+f*high
            multi=.46*multi+.54*float(g.multi)
            broad=.48*broad+.52*float(len(g.notes)>=3)
            velocity=.42*velocity+.58*g.gain
            if g.up is not None:
                kdir=np.clip(.56+g.direction_confidence*.43,.58,.96)
                direction=(1.-kdir)*direction+kdir*float(g.up)
            spread=float(g.spread or .012)
            play=max(play,.42+.53*g.confidence)
        # Look for the actual disappearance of the pressed strings. A soft
        # thumb can still ring when a short chord above it has stopped.
        muted=tap is not None or (amp<.179 and np.max(presence)<.61 and
             (broad<.46 or max(alt)<.33)) or (amp<.104 and power<.34)
        if not g and not tap and np.max(presence)<.52 and np.max(alt)<.35:muted=True
        if tap:velocity=tap.strength
        if muted:velocity=min(.51,velocity)
        held=[]
        cut,bridge=release_level(level[k:stop],power) if not muted else (0.,0.)
        if j==len(a)-1 or length<11 or next_on-k>165:bridge=0.
        for b in range(2):
            power_gate=level[k:stop]>max(.027,power*.135)
            ok=power_gate & (ring[:,b]>.36)
            if np.any(ok):d=.01*(1+int(np.flatnonzero(ok)[-1]))
            elif np.any(power_gate):d=.01*(1+int(np.flatnonzero(power_gate)[-1]))
            else:d=.059
            if g and not muted:
                estimated=np.clip(g.duration,.052,gap+.071)
                d=.64*d+.36*estimated
            if cut:d=min(d,cut+.018)
            if bridge>.55 and (broad>.55 or multi>.79) and d>.64*gap:
                d=max(d,gap*.991)
            held.append(float(np.clip(d,.052,2.4)))
        evidence=float(np.clip(.67*play+.33*min(1.,max(amp,power)*1.83),.08,1.))
        out.append(Touchpoint(float(stamp),float(thump),float(nail),float(multi),float(broad),float(velocity),
                    *held,float(direction),float(spread),evidence,index,bool(muted),bridge,energy_map[j],
                    tuple(map(float,descriptors[j])),tuple(map(float,stroke[j])),
                    tuple(map(float,registers[j]))))
    return tuple(out)

def listen(x,sr,events,cache=None,taps=()):
    if len(events)<3:return ()
    stop=min(round(len(x)*100/sr),round((events[-1].t+min(2.1,events[-1].duration+.51))*100))
    start=max(0,stop-1580)
    raw=getattr(cache,'raw',None)
    if raw is not None:grid=raw[start:stop]
    else:grid=spectrum(mono(x[round(start*sr*.01):round(stop*sr*.01)]),sr)
    return gather(grid,start*.01,events,taps)
