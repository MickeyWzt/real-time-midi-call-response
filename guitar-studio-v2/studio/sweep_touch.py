"""One swept hand can pass over strings still sounding from a prior stroke."""
from __future__ import annotations
from dataclasses import replace
import numpy as np

def strength(weights,strings):
    """Move the emphasis to playable strings without moving the melody.

    A low string not present in an inversion cannot transfer its entire
    energy to a single inner voice. Spread evidence over adjacent strings.
    """
    fretted=np.array([s for s,_ in strings])
    d=np.arange(6)[:,None]-fretted
    c=np.exp(-.5*(d/.68)**2)
    c/=c.sum(1,keepdims=True).clip(min=.35)
    power=np.asarray(weights)@c
    return power/max(.0001,power.sum())

def contact(notes,spec):
    """The note list still contains complete left-hand positions here."""
    if len(notes)<2:return notes
    heard=[s.place.attack for s in spec if len(s.place.attack)==6 and s.place.voice=='both']
    if not heard:return notes
    mean=np.mean(heard,axis=0)
    out=[]
    for j,(g,v) in enumerate(zip(notes,spec)):
        p=v.place
        if (len(g.strings)<3 or len(p.attack)!=6 or g.up is None or p.voice!='both'
              or p.slide or g.pitch_paths or g.contacts):
            out.append(g);continue
        old=out[-1] if out else None
        confidence=min(1.,p.certainty*(.7+.15*min(p.repeats,2)))
        power=strength(p.attack,g.strings)
        typical=strength(mean,g.strings)
        # Keep the structural feel of a part even when a new chord places
        # a given register on a different string. Retain the base variation
        # predicted for the real right hand by stroke.perform.
        scale=np.sqrt((power+.029)/(typical+.029))
        base=np.sqrt((power+.022)/(1./len(power)+.022))
        amp=(scale**.78*base**.52).clip(.39,1.74)
        natural=np.asarray(g.dynamics)
        target=natural**(1.-.29*confidence)*amp**confidence
        indices=np.arange(len(power))
        # On a returning brush a quiet bass may be the tail of the old
        # chord. Do not excite it again if the hand misses that string.
        # Maintain at least three struck strings and forbid a new harmony
        # borrowing a held note from the preceding grip.
        same=old and spec[j-1].group==v.group and old.root==g.root and old.quality==g.quality
        if (same and not v.entry and len(power)>=4 and not g.linked and confidence>=.51
              and j+1<len(notes) and p.connected>=.29
              and spec[j-1].place.connected>=.41 and spec[j-1].following>=spec[j-1].duration-.029):
            active={s:q for (s,q),h in zip(old.strings,old.string_hold) if h>=.72*(g.t-old.t)}
            tail=0.
            while len(indices)>3:
                a=indices[0] if g.up else indices[-1]
                s,q=g.strings[a]
                if active.get(s)!=q:break
                value=power[a]
                limit=(.165 if g.up else .092)*(.68+.32*confidence)
                if tail+value>=limit:break
                if value>.068 and value>.75*typical[a]:break
                if value>.104:break
                tail+=value
                indices=indices[1:] if g.up else indices[:-1]
        pressure=target[indices].copy()
        pressure/=max(.4,np.sqrt(np.mean(pressure**2)))
        pressure=pressure.clip(.23,1.92)
        def chosen(seq):return tuple(seq[i] for i in indices)
        offsets=chosen(g.offsets)
        hold=chosen(g.string_hold)
        out.append(replace(g,strings=chosen(g.strings),spread=max(offsets),offsets=offsets,
                      dynamics=tuple(map(float,pressure)),string_hold=hold,duration=max(hold)))
    # Left-hand stops. A held fretted note ends at the next actual strike
    # or grip change. It may cross a deliberately missed stroke; never a
    # damped gap or an open string tuned to the wrong pitch.
    for j,(g,v) in enumerate(zip(out,spec)):
        if j+1==len(out) or v.place.connected<.41 or v.place.slide:continue
        times=list(g.string_hold)
        for i,(s,pitch) in enumerate(g.strings):
            if times[i]<.72*(out[j+1].t-g.t):continue
            for k in range(j+1,min(j+4,len(out))):
                h=out[k]
                if spec[k].group!=v.group or spec[k].place.slide:break
                if spec[k-1].following<spec[k-1].duration-.029:break
                placed=dict(notes[k].strings)
                if placed.get(s)!=pitch:break
                tap={u:t for (u,_),t in zip(h.strings,h.offsets)}
                if s in tap:
                    if k>j+1:times[i]=max(times[i],h.t-g.t+tap[s])
                    break
                ring=dict((u,r) for (u,_),r in zip(notes[k].strings,notes[k].string_hold))[s]
                times[i]=max(times[i],min(2.12,h.t-g.t+ring))
                if spec[k].place.connected<.38:break
        if tuple(times)!=g.string_hold:
            out[j]=replace(g,string_hold=tuple(times),duration=max(times))
    return out
