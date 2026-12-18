"""Causal chord evidence in beats, shared across all twelve transpositions."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from .instrument import ROOT

ROT=(np.arange(12)[:,None]+np.arange(12))%12
MODEL=ROOT/'models'/'lead_harmony_1.npz'


def clear_shape(data,step,phase,previous):
    """An articulated new third or a complete arpeggio can outweigh a long key prior."""
    # Ignore the first analysis window spanning a bar line. Require repeated support
    # within the phrase, not a single chromatic passing note.
    age=min(2.45,phase-.075) if phase>.32 else 2.2
    frames=[(t/step,ns,w) for t,ns,r,w in data if t<=age*step and w>.29]
    if len(frames)<4:return None
    x=np.zeros(12)
    for _,ns,w in frames:
        for n in ns:x[n%12]+=w/len(ns)
    common=x.sum()
    pcs=np.flatnonzero(x>=max(1.24,.10*common))
    if len(pcs)<2 or x[pcs].sum()<.87*common:return None
    for pitch in pcs:
        r=int(pitch)
        intervals=set((pcs-r)%12)
        for third in (3,4):
            if intervals=={0,third,7}:return r,third
            if not intervals.issubset({0,third,7}):continue
            if previous and previous==(r,third) and 7 in intervals and phase>.05:return previous
            if intervals=={0,third} and .4<=phase<=1.6:
                first=[ns[0] for t,ns,w in frames if phase-t<.5 and len(ns)==1]
                last=[ns[0] for t,ns,w in frames if t<.45 and len(ns)==1]
                if (len(first)>=2 and len(last)>=2 and first[-1]%12==r and
                    last[-1]-first[-1]==third and x[r]>.28*common):return r,third
    return None


@lru_cache(1)
def model():
    # Offline updates on Mac share a read-only model collection with the previous release.
    update=ROOT/'studio'/MODEL.name
    path=update if update.is_file() else MODEL
    try:
        with np.load(path,allow_pickle=False) as f:
            weights=f['coef'].astype(float)
            if weights.shape==(241,2) and np.isfinite(weights).all():return weights
    except (OSError,KeyError,ValueError):pass
    return None


def features(data,step,phase,key):
    """data is historical age in seconds, pitches, polyphonic root and reliability."""
    size=len(data)
    x=np.zeros((size,12))
    roots=np.zeros_like(x)
    low=np.zeros_like(x)
    age=np.empty(size)
    for i,(offset,notes,r,w) in enumerate(data):
        age[i]=offset/step
        for n in notes:x[i,n%12]+=w/len(notes)
        if r>=0:roots[i,r%12]=w
        low[i,min(notes)%12]=w
    beat=np.maximum(0.,phase-age)
    v=np.stack([np.exp(-age*t) for t in (3.5,1.25,.42,.10)])
    start=(age<phase-.06)&(beat<.58)
    window=(age<phase-.06)
    on=((phase-age)%1.)
    anchor=(on>.09)&(on<.53)
    m=np.vstack((v,start,window,anchor*v[2]))
    def normalize(a):return a/np.maximum(.70,a.sum(1,keepdims=True))
    pooled=normalize(m@x)
    context=key/np.maximum(1.,key.sum(1,keepdims=True))
    recent=pooled[1]
    fields=np.vstack([pooled,normalize(m[[1,3,5]]@low),normalize(m[[1,3]]@roots),
                      context,np.minimum(pooled[2],.18),np.minimum(context[1],.085),
                      float(phase<.05)*pooled[[1,3]],float(phase<.05)*context])
    # The first dimension indexes each candidate root.
    z=fields[:,ROT].transpose(1,0,2).reshape(12,-1)
    return np.column_stack((z,np.ones(12))),recent,pooled


class Tracker:
    def __init__(self):
        self.key=np.zeros((2,12))
        self.last=None

    def read(self,data,step,phase,at):
        # Count a played pitch only once even as the listening windows overlap.
        if self.last is not None:
            gap=(at-self.last)/step
            if gap>2.:self.key.fill(0.)
            else:self.key*=np.exp(-gap/np.array([6.,22.]))[:,None]
        for age,notes,r,power in data:
            if self.last is not None and at-age<=self.last+.0001:continue
            for n in notes:self.key[:,n%12]+=power/len(notes)
        self.last=at
        return features(data,step,phase,self.key)

    def decide(self,data,step,phase,at,previous):
        from .backing import harmony
        coef=model()
        if coef is None:return None
        f,recent,pool=self.read(data,step,phase,at)
        # The soloist model is not a chord detector. If multiple strings are
        # consistently audible, retain the polyphonic listener and its voicing.
        multiples=sum(len(ns)>1 for _,ns,r,w in data)
        if multiples>=max(2,.135*len(data)):
            return harmony([(-t,ns,r,w) for t,ns,r,w in data],0.,step,previous)
        shape=clear_shape(data,step,phase,previous)
        if shape:return shape
        if phase>=1.5:
            # Once the player has established an interval, let the actual sounding
            # pitches outweigh the harmonic expectation learned across songs.
            old=harmony([(-t,ns,r,w) for t,ns,r,w in data],0.,step,previous)
            r,k=old
            energy=pool[2,r]+pool[2,(r+7)%12]+(pool[2,(r+k)%12] if k else 0.)
            if energy>=.60 or (previous==old and energy>=.40):return old
        logits=f@coef
        if previous is not None:
            logits[previous[0]]+=.24 if phase>.05 else .04
        probs=np.exp(logits-logits.max())
        # Prefer a shared bass tone across plausible harmonies when roots are uncertain.
        roots=probs.sum(1)
        support=np.roll(roots,7)+np.roll(probs[:,0],3)+np.roll(probs[:,1],4)
        r=int(np.argmax(roots+.48*support))
        third=3+int(np.argmax(probs[r]))
        if pool[2,(r+third)%12]<.095 or probs[r].max()/probs[r].sum()<.70:third=0
        return r,third
