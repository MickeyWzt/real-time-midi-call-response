"""Probabilistic local tonal centres, harmonic evidence and motif boundaries.

A sparse pitch set does not imply that a mode has been identified. The
posterior is retained so a low-confidence map never becomes a hard pitch mask.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.special import softmax
from .strings import INTERVALS,NAMES

MODES={
    'major':(0,2,4,5,7,9,11),'minor':(0,2,3,5,7,8,10),
    'mixolydian':(0,2,4,5,7,9,10),'dorian':(0,2,3,5,7,9,10),
    'phrygian':(0,1,3,5,7,8,10),'lydian':(0,2,4,6,7,9,11),
    'harmonic_minor':(0,2,3,5,7,8,11),'blues':(0,3,5,6,7,10),
    'locrian':(0,1,3,5,6,8,10)
}
PROFILES=[]
for i,(mode,steps) in enumerate(MODES.items()):
    base=np.full(12,-1.38)
    base[list(steps)]=.35
    base[0]=1.31
    base[3 if 3 in steps else 4]=.86
    base[7 if 7 in steps else 6]=.93
    PROFILES.extend(np.roll(base,k) for k in range(12))
PROFILES=np.array(PROFILES)
BIASES=np.repeat([0.,-.012,-.09,-.09,-.126,-.145,-.124,-.102,-.205],12)
SCALES=(PROFILES>0).astype(float)

def chroma(notes,weights=None):
    if weights is None:weights=np.ones(len(notes))
    p=np.zeros(12)
    for g,w in zip(notes,weights):
        if not g:continue
        c=list(set(int(n)%12 for n in g))
        p[c]+=w/math.sqrt(len(c))
    return p/max(1.e-10,p.sum())

def chord_for(notes,prefer=-1):
    if len(notes)<2:return -1,''
    pc=set(int(n)%12 for n in notes)
    options=[(root,q) for root in sorted(pc) for q,components in INTERVALS.items()
             if len(components)==len(pc) and pc=={(root+v)%12 for v in components}]
    return min(options,key=lambda x:(x[0]!=prefer,x[0]!=min(notes)%12,len(x[1]))) if options else (-1,'')

@dataclass(frozen=True)
class Key:
    tonic:int
    mode:str
    confidence:float
    weights:tuple
    profile:tuple
    tonic_prob:tuple
    @property
    def minor(self):
        return 3 in MODES[self.mode]
    @property
    def name(self):
        return NAMES[self.tonic]+('m' if self.minor else '')
    @property
    def scale(self):
        return tuple((self.tonic+k)%12 for k in MODES[self.mode])
    def describe(self):
        return dict(center=NAMES[self.tonic],mode=self.mode,tonic_support=round(self.confidence,3),
                    alternatives=[NAMES[int(i)] for i in np.argsort(-np.asarray(self.tonic_prob))[1:3]])

def infer(notes,weights=None,roots=None,prior=None):
    if not notes:raise ValueError('No pitched material')
    if weights is None:weights=np.ones(len(notes))
    weights=np.asarray(weights,float)
    pc=chroma(notes,weights)
    if roots is None:roots=[chord_for(g)[0] if len(g)>=3 else -1 for g in notes]
    valid=np.array(roots)>=0
    root=np.bincount(np.array(roots)[valid],weights=weights[valid],minlength=12).astype(float)
    root/=max(root.sum(),.01)
    first=roots[0] if roots[0]>=0 else min(notes[0])%12
    last=roots[-1] if roots[-1]>=0 else min(notes[-1])%12
    strength=.23*root
    strength[first]+=.078
    strength[last]+=.135
    scores=PROFILES@pc+BIASES+np.tile(strength,len(MODES))
    # A seventh or raised fourth only votes for a mode if it was actually played.
    if prior is not None:
        scores+=np.tile(np.asarray(prior.tonic_prob)*.17,len(MODES))
    temperature=min(19.,7.+math.sqrt(len(notes))*1.7)
    post=softmax(temperature*scores)
    probs=post.reshape(-1,12).sum(0)
    index=int(np.argmax(scores))
    k=index%12;mode=list(MODES)[index//12]
    blend=post@SCALES
    weights=np.clip(.70*blend+.30*SCALES[index]+.11*np.sqrt(pc),.02,1.)
    return Key(k,mode,float(probs[k]),tuple(map(float,weights)),tuple(map(float,pc)),tuple(map(float,probs)))

def local_key(events,prior=None):
    recent=events[-48:]
    end=recent[-1].t
    w=[min(1.,max(.18,g.duration))**.36*g.gain**.5*(.41+.59*math.exp((g.t-end)/6.)) for g in recent]
    key=infer([g.notes for g in recent],w,[g.root for g in recent],prior)
    if len(recent)>=9:
        tail=recent[-min(len(recent)//2,10):]
        newer=infer([g.notes for g in tail],w[-len(tail):],[g.root for g in tail])
        conflict=sum(p for p,x in zip(newer.profile,key.weights) if x<.42)
        if newer.tonic!=key.tonic and ((newer.confidence>.48 and conflict>.22) or
                (newer.confidence>.69 and key.confidence<.33)):
            return newer
    return key

def split_phrases(events,beat):
    starts=[0]
    if len(events)<3:return starts
    delta=np.diff([g.t for g in events])
    central=float(np.median(delta))
    for i,(gap,before,after) in enumerate(zip(delta,events,events[1:]),1):
        quiet=gap-before.duration
        leap=abs(max(after.notes)-max(before.notes))
        if (gap>max(1.66*central,1.19*beat) or quiet>max(.41*beat,.6*central)
                or (i-starts[-1]>=5 and gap>1.25*central and (leap>=5 or before.root!=after.root))):
            starts.append(i)
    return starts
