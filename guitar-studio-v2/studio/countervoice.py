"""Predict a second guitar voice given melody, rhythm and the preceding hand.

The targets are pinches (one, two, three or at least four strings) and
distance below the composed top note. The previous player is fully audible.
All proposed lower parts are hidden together, including the final cadence.
There is no phrase index or exemplar table.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit,log_softmax

MODEL='bass_1'
HISTORY=16
FUTURE=21
DIM=65
REACH=32
DILATIONS=(1,2,4,8,1)
def design(z,valid,seen):
    """Input channels are top, bass, size, inter-onset beats."""
    b,t,_=z.shape
    assert valid.shape==(b,t) and seen.shape==valid.shape
    top=z[:,:,0].astype('i')
    bass=z[:,:,1].astype('i')
    size=z[:,:,2]
    gap=np.clip(z[:,:,3],.094,4.)
    known=valid&seen
    n=np.maximum(1.,known.sum(1,keepdims=True))
    reg=np.rint((top*known).sum(1,keepdims=True)/n).astype(int)
    refpitch=top-reg
    relative=top-bass
    voices=known&(size>=2)
    moment=np.cumsum(np.pad(gap[:,:-1]*valid[:,:-1],((0,0),(1,0))),1)
    start=seen.sum(1)
    pos=moment-moment[np.arange(b),start.clip(max=t-1)][:,None]
    beats=np.pi*pos
    x=np.zeros((b,t,DIM),'f')
    i,j=np.ogrid[:b,:t]
    x[i,j,(top-reg)%12]=1.
    x[i,j,12+np.clip(top-np.roll(top,1,axis=1),-8,8)+8]=valid&np.roll(valid,1,axis=1)&(j>0)
    x[i,j,29+relative%12]=voices
    x[i,j,41+(size.astype(int)-1).clip(0,3)]=known
    x[:,:,45]=(top-62.)/12.
    x[:,:,46]=refpitch/10.
    x[:,:,47]=relative*known/20.
    x[:,:,48]=known
    x[:,:,49]=np.log2(gap/.5)
    x[:,:,50]=np.clip(pos/8.,-1.9,1.9)
    x[:,:,51:57]=np.stack([np.sin(beats*2),np.cos(beats*2),np.sin(beats),np.cos(beats),
                                    np.sin(.5*beats),np.cos(.5*beats)],-1)
    x[:,:,57]=(known*(size-1.)).sum(1,keepdims=True)/n
    x[:,:,58]=np.sum(voices,axis=1,keepdims=True)/n
    x[:,:,59]=np.sum(voices&(relative>=9),axis=1,keepdims=True)/n
    x[:,:,60]=np.sum(voices*relative,axis=1,keepdims=True)/np.maximum(1.,np.sum(voices,axis=1,keepdims=True)*15.)
    x[:,:,61]=np.sum(known*(top<=52),axis=1,keepdims=True)/n
    x[:,:,62]=np.sum(known*(size>=3),axis=1,keepdims=True)/n
    x[:,:,63]=np.maximum(0.,(np.count_nonzero(valid,1)[:,None]-j+np.argmax(valid,1)[:,None]-1)/18.)
    x[:,:,64]=valid
    return x*valid[:,:,None]

@lru_cache(2)
def weights(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz')) as f:return dict(f)

def predict(x,w=None):
    w=weights() if w is None else w
    v=x[...,-1:]
    a=(x@w['in_w']+w['in_b'])*v
    for i,d in enumerate(DILATIONS):
        k=str(i)
        t=a-a.mean(-1,keepdims=True)
        h=t/np.sqrt((t*t).mean(-1,keepdims=True)+1.e-5)*v
        buf=np.pad(h,((0,0),(d,d),(0,0)))
        y=np.concatenate([buf[:,:-2*d],h,buf[:,2*d:]],axis=-1)
        u,g=np.split(y@w['f'+k]+w['b'+k],2,axis=-1)
        a+=v*((u*expit(g))@w['u'+k]+w['c'+k])
    return a@w['out_w']+w['out_b']

def infer(events,rows,beat):
    history=events[-HISTORY:]
    n=len(rows);m=len(history);t=max(len(r) for r in rows)+m
    raw=np.zeros((n,t,4),'f')
    use=np.zeros((n,t),bool)
    seen=np.zeros_like(use)
    for j,g in enumerate(history):
        d=history[j+1].t-g.t if j+1<m else max(g.duration,.5*beat)
        raw[:,j]=[max(g.notes),min(g.notes),len(g.notes),d/beat]
    seen[:,:m]=True
    for i,row in enumerate(rows):
        raw[i,m:m+len(row)]=[[p.pitch,0,1,p.gap] for p in row]
        use[i,:m+len(row)]=True
    logits=predict(design(raw,use,seen))[:,m:]
    return log_softmax(logits[:,:,:4],axis=-1),log_softmax(logits[:,:,4:],axis=-1)
