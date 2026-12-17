"""Soft string and pitch evidence for sustained chord positions."""
from functools import lru_cache
import numpy as np
from . import fretting as m
from .harmony import chord

MODEL='position_1'
FORECAST='fretting_2'
def keys(grid,times):
    # Two harmonic salience observations per played attack. No raw audio.
    index=(np.asarray(times)[:,None]+np.arange(3,13)).clip(0,len(grid)-1)
    a=grid[index,1,:].astype('f')
    gate=np.minimum(1.,a.max(-1,keepdims=True)/np.maximum(.00001,a.max((1,2),keepdims=True)))
    side=np.roll(a,1,2)+np.roll(a,-1,2)
    sharp=np.maximum(.0,a-.39*side)
    peaks=np.sqrt(sharp/a.max((1,2),keepdims=True).clip(.00001))
    return np.concatenate([np.mean(peaks*gate**.35,1),peaks.max(1)],1).astype('f')

def position(h,stroke,levels):
    a,x=m.material(h)
    on=(a>0).astype('f')
    w=on/on.sum(1,keepdims=True)
    p=(a-32).clip(0,49)
    c=stroke[:,:6];b=stroke[:,6:12]
    answer=[]
    for v in (c.mean(0),b.mean(0),b.max(0),c.max(0)):
        q=on*v
        answer.extend([q,q.sum(1),np.square(on-v).sum(1)])
    for note in [levels[:,:80].mean(0),levels[:,80:].max(0)]:
        u=note[p];v=note[p+12];s=note[p+19]
        # Include missing power above the fundamental as well as the
        # partial that could be explained by an octave lower string.
        air=u-.62*note[(p-12).clip(0)]
        for t in (u,v,s,air):
            answer.extend([t*on,(t*w).sum(1),(t*on).sum(1)])
        answer.extend([np.sum(u*w*b.mean(0),1),np.sum(u*w*c.mean(0),1)])
    return np.column_stack([x,*answer]).astype('f')

def guess(h,stroke,levels,w=None):
    x=position(h,stroke,levels)
    score=m.rank(x,m.weights(MODEL) if w is None else w)
    return m.palette(h)[int(score.argmax())]

def characteristics(board):
    on=board>=0
    first=on.argmax(1)
    last=5-on[:,::-1].argmax(1)
    step=np.arange(6)
    gaps=(step>first[:,None])&(step<last[:,None])&~on
    return np.c_[on,first/3.,(5-last)/3.,gaps.any(1),gaps[:,1:5],
          on.sum(1)/5.,(board==m.TUNE).sum(1)/3.,m.pose(board)[2]/8.]

def features(h,prior,context,earlier=()):
    x=m.vectors(h,prior,context)
    pool=m.material(h)[0]
    new=characteristics(pool)
    old=characteristics(m.board([*earlier,prior]))
    prev=old[-1]
    habits=old.mean(0)
    # Change of string set and physical finger travel are different costs.
    return np.c_[x,np.broadcast_to(np.r_[prev,habits],(len(x),2*len(prev))),
        abs(new-prev),abs(new-habits),new*prev,new*habits].astype('f')
