"""Match short, naturally connected strokes to the generated rhythm and harmony.

Each region starts and ends on a generated chord change or metric boundary.
Only the time *inside* a short group comes from the recorded hand movement.
"""
from __future__ import annotations
from dataclasses import replace

import numpy as np

from .events import Touch


def token(g):
    return g.root,g.quality,g.notes if g.root<0 else ()


def onset(g):
    return g.t if g.capture is None else g.capture


def _block(bank, guide, end, beat, mode, used, last, rng):
    target=token(guide[0])
    start=guide[0].t
    span=end-start
    if len(guide)<2 or span<.245:
        return guide
    gaps=np.diff([x.t for x in guide]+[end])
    aim=np.median(gaps)
    # The model decides how dense the answer should be. A fill may select
    # fewer or more movements when it reaches the same beat without warping.
    scale={'answer':1.,'space':.83,'develop':1.09}[mode]
    options=[]
    for a,first in enumerate(bank):
        if token(first)!=target or len(first.notes)<3:
            continue
        for b in range(a+1,min(len(bank),a+7)):
            final=bank[b]
            if token(final)!=target or len(final.notes)<3:
                break
            gap=onset(final)-onset(bank[b-1])
            if gap>min(.9,1.68*beat) or gap<.065:
                break
            elapsed=onset(final)-onset(first)
            remain=span-elapsed
            if remain<max(.075,.43*min(.38,final.duration)):
                break
            if remain>min(.90,max(.24,final.duration*1.76,aim*1.86)):
                continue
            count=b-a+1
            if count>len(guide)*1.58 or count<len(guide)*.54:
                continue
            # Compare to the learned beat pattern without quantizing the new phrase.
            ids=np.array([i for i in range(a,b+1)])
            at=np.array([onset(x)-onset(first) for x in bank[a:b+1]])
            offset=np.abs(at[:,None]-np.array([g.t-start for g in guide]))
            nearest=offset.argmin(1)
            rhythm=.5*(offset.min(0).mean()+offset.min(1).mean())
            similar=sum(g.up==guide[j].up for g,j in zip(bank[a:b+1],nearest))/count
            density=abs(np.log(count/(len(guide)*scale)))
            level=abs(first.gain-guide[0].gain)
            final_span=np.clip(final.duration,.09,.80)
            cost=2.2*density+1.8*rhythm/beat+.91*abs(np.log(remain/final_span))
            cost+=.48*np.mean(used[ids])+.23*level+.43*(1-similar)
            cost+=.62*(first.up!=guide[0].up)+.19*(first.up is True)
            if last is not None:
                cost+=1.1*(last.source==a)+.94*(a<=last.source<=b)
            if mode!='space':
                cost+=.21*(count==2 and len(guide)>3)
            cost+=rng.normal(0,.14)
            options.append((cost,a,b))
    if not options:
        return guide
    cost,a,b=min(options)
    if cost>2.3:
        return guide
    # Preserve intra-stroke dynamics. A common level change per group keeps
    # the ups lighter than the downs when that was how the guitarist played.
    source=bank[a:b+1]
    base=max(.15,np.mean([g.gain for g in source]))
    adjustment=np.clip(np.mean([g.gain for g in guide])/base,.66,1.4)
    times=[start+onset(g)-onset(source[0]) for g in source]+[end]
    return [Touch(t=t,duration=max(.051,times[k+1]-t),strings=g.strings,
                  gain=float(adjustment*g.gain),up=g.up,spread=g.spread,
                  root=g.root,quality=g.quality,articulation='strum',
                  source=g.source,linked=k>0)
            for k,(t,g) in enumerate(zip(times,source))]


def connect(bank,guide,beat,mode,rng):
    if len(bank)<4 or len(guide)<3 or any(g.articulation=='moving-chord' for g in bank):
        return guide
    out=[]
    used=np.zeros(len(bank))
    i=0
    while i<len(guide)-1:
        g=guide[i]
        if len(g.notes)<3:
            out.append(g)
            i+=1
            continue
        j=i+1
        while j<len(guide)-1 and token(guide[j])==token(g) and len(guide[j].notes)>=3:
            if j-i>=6 or guide[j].t-g.t>=1.86*beat:
                break
            j+=1
        phrase=_block(bank,guide[i:j],guide[j].t,beat,mode,used,out[-1] if out else None,rng)
        for note in phrase:
            used[note.source]+=1
        out.extend(phrase)
        i=j
    last=guide[-1]
    # Prefer a long, stable attack to end the reply, especially after fast strumming.
    if len(last.notes)>=3:
        matches=[g for g in bank if token(g)==token(last) and g.up==last.up and len(g.notes)>=3]
        if matches:
            src=max(matches,key=lambda g:(min(g.duration,.83)+.11*(g.source!=out[-1].source)
                                          -.025*used[g.source]-.030*abs(1.-g.gain)))
            last=replace(last,strings=src.strings,spread=src.spread,source=src.source)
    out.append(last)
    return out
