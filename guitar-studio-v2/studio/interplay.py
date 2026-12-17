"""Independent finger actions between two gestures of the picking hand."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit,softmax
from .strings import TUNING

NAME='interplay_1'
BINS=7
K=4

def columns(notes):
    n=len(notes)
    t=np.empty(n)
    strength=np.empty(n)
    strings=np.zeros((n,6))
    hold=np.zeros((n,6))
    for i,g in enumerate(notes):
        t[i]=g.t
        strength[i]=g.gain
        for j,(s,p) in enumerate(g.strings):
            strings[i,s]=p
            hold[i,s]=g.string_hold[j] if g.string_hold else g.duration
    return t,strings,hold,strength

def prior(notes):
    if not notes:return np.zeros(10,'f')
    x,p,h,v=columns(notes)
    dt=np.diff(x).clip(.04,2.)
    singles=(p>0).sum(1)==1
    strong=np.percentile(v,82.)
    small=(v<strong*.56)&singles
    return np.array([np.mean(singles),np.mean(small),np.mean((p[:,:2]>0).any(1)),
        np.mean((p[:,-2:]>0).any(1)),np.mean((p>0).sum(1))*.28,
        np.mean(h.max(1)<.18),np.mean(np.max(p,1)<57),np.std(np.log(v.clip(.031))),
        np.mean(dt<.19) if len(dt) else 0.,np.median(dt) if len(dt) else .27],'f')

def mainnotes(notes):
    return np.array([i for i,g in enumerate(notes) if g.multi],dtype=int)

def design(notes,bpm_step,context):
    t,key,hold,force=columns(notes)
    gap=np.diff(t).clip(.036,2.)
    beat=gap/np.clip(bpm_step,.19,1.45)
    s=(key>0)
    fret=(key-np.asarray(TUNING))*s
    base=np.where(fret>0,fret,99).min(1)
    base=np.where(base>29,0,base)
    size=s.sum(1)
    top=np.max(key,axis=1)
    low=np.where(s,key,127).min(1)
    width=(top-low)/14.
    norm=np.log((force/np.percentile(force,82.).clip(.01)).clip(.028,2.))
    life=hold.max(1)
    duration=life[:-1]/gap
    pressed=np.sum(((key[:-1]==key[1:])&s[:-1]),axis=1)
    near=np.sum(s[:-1]&s[1:],axis=1)
    step=np.abs(np.diff(base)).clip(0,6)
    rise=np.diff(norm)
    repeated=pressed/np.maximum(size[:-1],size[1:])
    triplet=np.minimum(abs(beat-2/3.),abs(beat-4/3.))
    meter=np.sin(beat*np.pi)**2
    a=np.column_stack([s,size/4.,width,base*.145,norm,(top-65.)/8.,(low-50.)/8.,life.clip(.0,1.)*2.])
    g=np.column_stack([np.log(gap/.33),np.log(beat/.7),np.log(np.maximum(.1,duration)),step*.41,
             pressed*.35,near*.35,repeated,rise,np.diff(low)/6.,np.diff(top)/5.,
             meter,np.minimum(.5,triplet)*2.,np.minimum(.5,abs(beat-.75))*2.,
             np.minimum(.5,abs(beat-1.))*2.,np.minimum(.5,abs(beat-.5))*2.])
    pre=g[np.arange(len(g)).clip(1)-1]
    nxt=g[np.minimum(len(g)-1,np.arange(len(g))+1)]
    return np.column_stack([a[:-1],a[1:],g,pre,nxt,context]).clip(-3.5,3.5).astype('f')

@lru_cache(3)
def model(name=NAME):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz')) as z:
        return dict(z)

def predict(x,w=None):
    if w is None:w=model()
    x=((x-w['avg'])/w['sd']).clip(-3.6,3.6)
    for i in range(3):
        a=x@w[str(i)+'W']+w[str(i)+'B']
        h=a*expit(a)
        x=x+h if i else h
    return x@w['headW']+w['headB']

def interpret(logits):
    modes=softmax(logits[:,:BINS],axis=1)
    head=logits[:,BINS:].reshape(-1,6,11)
    return (modes,softmax(head[:,:,:K],axis=-1),softmax(head[:,:,K:K+4],axis=-1),
            head[:,:,K+4:].clip(-2.4,2.4))
