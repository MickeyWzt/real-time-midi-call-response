"""Project a heard hand onto a new shape, independently of chord choice.

Avoid exciting the bass anew on every brush. The contact sequence is
conditional on earlier releases. An incomplete sweep always acts on a
contiguous part of the chosen voicing and never introduces another pitch.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from . import accent

def evidence(cycle):
    ph={i:np.asarray(p.strokes[-3:],'f') for i,p in enumerate(cycle.places) if p.strokes and p.voice=='both'}
    if len(ph)<2 or cycle.thumb:return None
    all_data=np.concatenate(list(ph.values()))
    if len(all_data)<5:return None
    center=float(np.median(all_data[:,4]))
    for a in ph.values():a[:,4]=np.clip((a[:,4]-center)/9.,-1.75,1.4)
    stat=accent.gather(accent.relative(all_data))
    sustain=np.mean([p.connected for p in cycle.places if p.voice=='both'])
    # A broad uninterrupted strum has a different distribution from
    # rhythmic dabs, especially through compression or overdrive.
    open_string=float(np.clip((.80-sustain)/.41,0.,1.))
    scattered=float(np.clip((stat[11]-.044)/.11,0.,1.))
    dosage=float(np.clip(open_string*(.51+.49*scattered)*min(1.,len(all_data)/8.),.0,1.))
    return ph,stat,dosage

def realize(spec,c,carry,seed,turn):
    a=evidence(c)
    if not a:return None
    ph,ctx,dose=a
    if dose<.14:return None
    keys=[];x=[]
    for j,v in enumerate(spec):
        i=v.phase
        if i not in ph:continue
        before=spec[j-1].duration if j else c.advance((i-1)%len(c.places))
        new=float(v.entry and (j>0 or not carry))
        x.append(accent.condition(ph[i],ctx,before,min(v.duration,v.following),new))
        keys.append(j)
    if not x:return None
    states=accent.STATES
    x=np.stack(x)
    data=np.c_[np.repeat(x,states+1,0),accent.previous(np.tile(np.arange(states+1),len(x)))]
    scores,motion=accent.estimate(data)
    scores=scores.reshape(len(x),states+1,states)
    motion=motion.reshape(len(x),states+1,states,-1)
    # Allocate the posterior among successive passes. Uncertain repeated
    # accents can breathe; clearly detached and clearly ringing phases
    # stay different. Do not sample independently for every string.
    out={};position={};last=4;prev=-2
    rng=np.random.default_rng([294118,int(seed),int(turn)])
    origin={i:float(rng.uniform(.29,.71)) for i in ph}
    for n,j in enumerate(keys):
        if prev!=j-1:last=4
        v=spec[j];i=v.phase
        direct=x[n,:accent.D]
        p=scores[n,last]
        posterior=p@motion[n,last]
        bass=float(np.clip(.69*direct[0]+.31*p[2:].sum(),0.,1.))
        ringing=float(np.clip(.77*(p[1]+p[3])+.23*np.clip((direct[1]-.41)*1.72,0.,1.),0.,1.))
        count=position.get(i,0)
        position[i]=count+1
        quantile=.5 if count==0 else .20+.60*((origin[i]+count*.61803)%1.)
        low=bass>.52 if count==0 else bass>(.26+.56*quantile)
        ring=ringing>quantile
        state=2*int(low)+int(ring)
        target=motion[n,last,state]
        ratio=float(.35*direct[1]+.29*posterior[1]+.36*target[1])
        # The direct dynamic impression is more important than a mean
        # prediction with low variance. The learned variables mostly drive
        # reach, release and their cross-gesture correlations.
        width=float(5.*(.47*posterior[2]+.31*target[2]+.22*direct[2]))
        direction=float(.72*direct[5]+.28*posterior[5])
        db=float(9.*(.72*direct[4]+.28*target[4]))
        out[j]=dict(low=bool(low),ring=bool(ring),bass=bass,reach=width,gate=ratio,
               direction=direction,pressure=db,top=float(direct[3]),center=float(direct[7]),
               state=state,dose=dose)
        prev=j;last=state
    return out

def cut(g,v,act,j,final,carry):
    if not g.multi or g.up is None or v.place.slide or g.pitch_paths or g.contacts:return g
    n=len(g.strings)
    use=act['dose']
    if use<=.12:return g
    first=v.entry and (not carry or j!=0)
    # A full change should sound the new root. A pickup inside the old
    # harmony is free to leave it out. No partial fingering on the final
    # cadence or a moving chord.
    include=act['low']
    outer=act['center']
    clipped=n;start=0
    if n>=3 and not final:
        want=int(round(act['reach']+.18))
        minimum=3 if first or include else 2
        if not first and not include and use>.41 and g.strings[0][0]<=1:
            want=min(n-1,want)
        clipped=int(np.clip(round((1.-use)*n+use*want),minimum,n))
        if not include and not first and outer>.47:
            start=n-clipped
        elif not first and include and act['top']>.58 and clipped<n and outer>.43:
            clipped=min(clipped+1,n)
    stop=start+clipped
    take=slice(start,stop)
    now=g.strings[take]
    direction=g.up
    if use>.55 and v.place.repeats>=2:
        if act['direction']>.765:direction=True
        elif act['direction']<.18:direction=False
    spread=g.offsets[take]
    if direction!=g.up:spread=tuple(reversed(spread))
    dt=min(spread)
    offsets=tuple(float(a-dt) for a in spread)
    hold=g.string_hold[take]
    if not final and v.duration>.123 and v.place.connected<.77:
        # Preserve hand lift landmarks and tap space. A ringing note with
        # a deliberately skipped next contact keeps its original duration.
        intended=np.clip(act['gate'],.18,1.)*min(v.following,v.duration,.57)
        held=[]
        for offset,t in zip(offsets,hold):
            u=use*(.76 if act['ring'] else .91)
            if t>v.duration+.01 or v.duration>.64:u=0.
            held.append(float(max(offset+.031,(1.-u)*t+u*intended)))
        hold=tuple(held)
    amplitude=g.dynamics[take]
    # Dynamics are amplitudes. A shorter section of the rake is not a
    # full chord normalized up to the same level.
    q=float(np.clip(10.**(act['pressure']/20.),.29,1.72))
    gain=g.gain**(1.-.49*use)*q**(.49*use)
    if not first and not final:gain*=np.clip((clipped/n)**.31,.72,1.)
    gain=float(np.clip(gain,.22,1.53))
    return replace(g,strings=now,offsets=offsets,spread=max(offsets),string_hold=hold,
            duration=max(hold),up=direction,dynamics=amplitude,gain=gain)

def perform(notes,spec,plan,carry):
    return [cut(g,spec[i],plan[i],i,i==len(notes)-1,carry) if i in plan else g
            for i,g in enumerate(notes)]
