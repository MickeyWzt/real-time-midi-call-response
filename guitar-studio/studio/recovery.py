"""Last resort for one overloaded, sustained chord with a missing onset.

The ordinary recognizer has first refusal. This detector does not replace the
recording, estimate the missing waveform, or invent a direction from a sustain.
"""
from __future__ import annotations

from collections import Counter
import numpy as np

from .events import Touch
from .features import SR,HOP,change_rate,mono
from .listen import active_length,unpitched
from .pitch import identify
from .texture import counter


def full_scale_fraction(audio):
    return float(np.count_nonzero(np.abs(audio)>=.9998)/max(1,audio.size))


def recover_chord(audio,rate,gate_db):
    """Return a single undirected gesture only with repeated harmonic support."""
    x=change_rate(mono(audio),rate,SR)
    if len(x)<.83*SR:
        return []
    power=np.sqrt(np.mean(x[:len(x)//HOP*HOP].reshape(-1,HOP)**2,1))
    top=float(power.max())
    if top<max(.15,10**(gate_db/20)):
        return []
    loud=np.flatnonzero(power>.10*top)
    distinct=np.flatnonzero(power>.28*top)
    if not len(loud) or np.max(np.diff(distinct),initial=0)>20:
        return []
    first=int(loud[0])
    # A separate, renewed attack isn't one stationary chord.
    if first>0 and np.median(power[max(0,first-12):first])>.064*top:
        return []
    if first+76>len(power) or np.max(power[first:first+25])<.68*top:
        return []
    late=power[first+38:]
    if len(late)>10 and np.any((late[10:]>.56*top)&(late[10:]>3.*late[:-10])):
        return []
    at=max(0,first*HOP-round(.012*SR))
    if all(unpitched(x[at+i:at+i+1960]) for i in (1200,3600,6000)):
        return []
    # No chord name, direction or recorded pitch prior is supplied. A clipped
    # single note may have many harmonics, so require support over time.
    prior=np.zeros(15,'f')
    prior[1]=1.
    votes=[]
    for delay in (.18,.38,.58,.78,.98,1.18):
        a=first*HOP+round(delay*SR)
        segment=x[a:a+round(.18*SR)]
        if len(segment)<.16*SR or np.mean(segment**2)<(.048*top)**2:
            continue
        texture=counter().observe(segment)
        if texture[0][0]>.65:
            continue
        reading=identify(segment,prior,None,texture)
        if (reading and len(reading.strings)>=3 and reading.root>=0 and
                len({n%12 for _,n in reading.strings})>=3 and reading.support>.32):
            votes.append(reading)
    if len(votes)<3:
        return []
    (root,quality),n=Counter((v.root,v.quality) for v in votes).most_common(1)[0]
    if n<3 or n*4<3*len(votes):
        return []
    grip=max((v for v in votes if (v.root,v.quality)==(root,quality)),key=lambda v:v.support)
    return [Touch(at/SR,active_length(x[at:]),grip.strings,root=root,quality=quality,
                  articulation='sustained-chord',source=0,capture=at/SR,up=None,
                  confidence=min(.49,float(grip.support)))]
