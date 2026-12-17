"""A left hand kept in place through many right-hand contacts.

Enumerate playable shapes, including intentionally dead internal strings.
Rank *positions* for the next harmony from how the player used the neck,
density on each string and the previous harmonic motion. A position is not
a demand that the right hand sound every note at every subdivision.
"""
from __future__ import annotations
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path
import numpy as np
from scipy.special import expit
from .strings import TUNING,INTERVALS
from . import grips

MODEL='fretting_1'
TUNE=np.array(TUNING,dtype='i')
COLOR=('7','m7','maj7','6','add9')
FAMILIES=tuple(INTERVALS)
CAP=144

def assignments(h):
    # A muted internal string is under the side of a fretting finger.
    # With one gap only, its adjacent bass finger must therefore be down.
    color=set(h.notes)
    need={h.root,h.notes[1],h.notes[-1]} if h.quality in COLOR else color
    for w in range(3,6):
        for active in combinations(range(6),w):
            span=active[-1]-active[0]+1
            if span>w+1:continue
            holes=[s for s in range(active[0]+1,active[-1]) if s not in active]
            if holes and (active[0]>=2 or holes[0]>active[0]+2):continue
            limits=[tuple(TUNING[s]+i for i in range(15) if (TUNING[s]+i)%12 in color)
                     for s in active]
            for notes in product(*limits):
                if any(b<=a for a,b in zip(notes,notes[1:])):continue
                if not need<={p%12 for p in notes}:continue
                if holes:
                    if notes[0]%12!=h.root:continue
                    s=holes[0]-1
                    if notes[active.index(s)]==TUNING[s]:continue
                if notes[0]<48 and notes[1]-notes[0]<5:continue
                positive=[p-TUNING[s] for s,p in zip(active,notes) if p>TUNING[s]]
                if positive and max(positive)-min(positive)>3+int(min(positive)>6):continue
                if positive and max(positive)>8 and len(positive)<w:continue
                pair=tuple(zip(active,notes))
                if grips.possible(pair):yield pair

@lru_cache(168)
def palette(h):
    base=[g.strings for g in grips.palette(h.root,h.quality)]
    items=list(dict.fromkeys([*base,*assignments(h)]))
    if len(items)<=CAP:return tuple(items)
    def cost(item):
        positive=[p-TUNING[s] for s,p in item if p>TUNING[s]]
        span=max(positive,default=0)-min(positive,default=0)
        omission=len(h.notes)-len({p%12 for _,p in item})
        return (span+.21*min(positive,default=0)+.44*omission+.31*len(set(positive))+
                1.3*(item[0][1]%12!=h.root))
    picked={}
    ordered=sorted(items,key=cost)
    for q in ordered:
        k=(q[0],q[-1],len(q))
        picked.setdefault(k,q)
    return tuple(dict.fromkeys([*picked.values(),*ordered]))[:CAP]

def board(items):
    a=np.full((len(items),6),-1,'i')
    for i,row in enumerate(items):
        for s,p in row:a[i,s]=p
    return a

def pose(a):
    high=np.max(a,axis=1)
    low=np.min(np.where(a>0,a,100),axis=1)
    frets=a-TUNE
    down=frets>0
    reach=np.max(frets,axis=1)
    neck=np.min(np.where(down,frets,32),axis=1)
    neck=np.where(neck==32,0,neck)
    return low,high,neck,reach-neck

@lru_cache(180)
def material(h):
    items=palette(h)
    a=board(items)
    played=a>0
    bottom,top,neck,stretch=pose(a)
    dead=np.array([p[-1][0]-p[0][0]+1-len(p) for p in items])
    first=np.array([p[0][0] for p in items])
    width=played.sum(1)
    distinct=np.array([len({n%12 for s,n in q}) for q in items])
    footprint=np.array([len({n-TUNING[s] for s,n in q if n>TUNING[s]}) for q in items])
    reach=top-bottom
    labels=np.stack([np.any(played & ((a-h.root)%12==i),axis=1) for i in range(12)],1)
    static=np.c_[played,a==TUNE,labels,(bottom-46.)/9.,(top-64.)/9.,neck/7.,stretch/3.,
        (width-4.)*.75,dead,first*.49,(bottom%12==h.root),(top%12==h.root),
        (reach-18.)/10.,(len(h.notes)-distinct),width-distinct,(footprint-2.)*.7,
        (a==TUNE).sum(1)*.54,np.maximum(.0,neck-7)*.28]
    return a,static.astype('f')

def style(z):
    # Last few bars of contact observations. No reuse of fret sequence.
    if not len(z):return np.zeros(28,'f')
    z=np.asarray(z,'f')
    return np.r_[z[:,:6].mean(0)*4.,z[:,:6].std(0)*4.,
          z[:,6:12].mean(0),z[:,6:12].std(0)*2.,
          np.mean(z[:,12:18]),np.std(z[:,12:18]),
          np.mean(z[:,18]),np.std(z[:,18])].astype('f')

def vectors(h,prev,context):
    x,u=material(h)
    bass,top,pos,_=pose(x)
    old=board([prev])
    was,above,neck,_=pose(old)
    mask=(x>=0)&(old>=0)
    distance=abs(x-old)
    diff=abs(pos-neck)
    common=(mask&(distance==0)).sum(1)
    change=(mask*np.minimum(distance,8)).sum(1)
    travel=np.max(distance*mask,1)
    motion=np.c_[(top-above)/9.,(bass-was)/9.,(pos-neck)/8.,
              abs(top-above)/7.,abs(bass-was)/7.,diff/5.,np.maximum(diff-3.,0.)/5.,
              common*.46,change/12.,travel/7.,np.sum(mask,1)*.32,
              (top==above),(bass==was),np.sum((x>=0)!=(old>=0),1)*.47]
    joins=np.broadcast_to(np.r_[context,float(len(h.notes)==4),
            np.array([h.quality==q for q in FAMILIES],dtype='f')],(len(x),len(context)+1+len(FAMILIES)))
    return np.c_[u,motion,joins].astype('f')

@lru_cache(5)
def weights(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as f:return dict(f)
def rank(x,w=None):
    if w is None:w=weights()
    a=((x-w['mean'])/w['scale']).clip(-3.7,3.7)
    for i in range(3):
        a=a@w['w'+str(i)]+w['b'+str(i)]
        if i<2:a=a*expit(a)
    return a[...,0]
