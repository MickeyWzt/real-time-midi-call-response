"""Acoustic body and playing position estimates. No room calibration required."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import softmax
from .flight import R,trace
from .features import change_rate
from .articulator import run,weights,describe
from .instrument import bank,SR
NAME='surface_1'
TYPES=('kick','side-slap','upper-bout','top-slap','harmonic','palm-mute','bridge','soundhole')

@dataclass(frozen=True)
class Color:
    bridge:float=.5
    muted:float=0.
    confidence:float=0.
    notes:int=0
    def describe(self):
        if not self.notes:return {}
        return dict(bridge_fraction=round(self.bridge,3),damping=round(self.muted,3),
                    position_support=round(self.confidence,3),measured=self.notes)

def measure(y,sr,events):
    candidates=[g for g in events if not g.multi and g.duration>.104 and not g.pitch_paths]
    if not candidates:return Color()
    samples=change_rate(y,sr,R)
    curves=[]
    index=np.unique(np.linspace(0,len(candidates)-1,min(15,len(candidates)),dtype=int))
    for i in index:
        g=candidates[i];start=max(0,round((g.t-.009)*R))
        end=round((g.t+min(1.4,g.duration+.047))*R)
        clip=samples[start:end]
        if len(clip)<860:continue
        curves.append(describe(trace(clip)))
    if not curves:return Color()
    scores=softmax(run(np.stack(curves),weights(NAME))[:,:8]/1.44,1)
    # A muted string does not inform the location of the next ordinary pick.
    ordinary=scores[:,6:].sum(1)
    bridge=scores[:,6].sum()/max(.00001,float(ordinary.sum()))
    support=np.abs(scores[:,6]-scores[:,7]).mean()
    return Color(float(bridge),float(scores[:,5].mean()),float(support),len(curves))

def choose(shot,normal,key,profile,last,rng):
    """Pick a measured playing surface, then select the attack layer.
    A player can alternate pressure on one string without changing guitars.
    """
    if profile.family!='steel':return None
    s,p=shot.s,shot.p
    if shot.technique in ('slide','hammer','pull-off','bend','trill'):return None
    other=bank('soundboard')
    v=profile.surface
    layer=shot.layer
    is_muted=shot.technique in ('palm-mute','dead')
    if shot.technique=='harmonic':
        keys=[k for k in other.info if k[2]==9 and k[1]==p]
        if keys:return other,min(keys,key=lambda k:abs(k[0]-s))
        return None
    # A single, ambiguous pluck must not suddenly mute a pitched inner
    # voice. Short, open-string syncopation is not a palm mute.
    if is_muted or (v.notes>=3 and v.confidence>.31 and v.muted>.68
                    and shot.hold<.26*SR and shot.direction is None):
        layer+=6
    elif v.notes and v.confidence>.24 and v.bridge>.62:
        layer+=3
    elif not v.notes or v.confidence<.19:return None
    # Retain the body of longer ringing notes, including the decay tail.
    def feasible(layer):
        k=(s,p,layer)
        if k not in other.info:return False
        z=other.info[k]
        return layer>=6 or (z['samples']>shot.hold+.06*SR and z['release']>.42*shot.hold)
    offsets=(1,-1) if shot.gain>.84 else (-1,1)
    available=[(s,p,k) for k in (layer,layer+offsets[0],layer+offsets[1]) if
               layer//3==k//3 and feasible(k)]
    if not available:return None
    if last and last[0]=='soundboard' and last[1]==available[0] and len(available)>1:
        if rng.random()<.78:return other,available[1]
    return other,available[0]
