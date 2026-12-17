"""Estimate whether a proposed line develops the preceding performance.

Trained on natural continuations versus alternatives of identical length
and timing, including samples from the conditional route model itself.
This is a distributional signal, not a listener rating.
"""
from __future__ import annotations
import numpy as np
from .partner import H,F,K,R
from . import spans

MODEL='development_1'
WIDTH=128

def features(code,gaps,valid):
    b,t=code.shape
    x=np.zeros((b,t,WIDTH),'f')
    i,j=np.ogrid[:b,:t]
    p=code.astype('i')-R
    pc=p%12
    before=valid&(j<H)
    after=valid&(j>=H)
    past=(before&(j!=H-1))
    past_count=np.maximum(1,past.sum(1,keepdims=True))
    span=after.sum(1,keepdims=True)
    edge=(j==H-1)|(j==H-1+span)
    log=np.log2(gaps.clip(.043,3.5)).astype('f')
    rel=log-(log*past).sum(1,keepdims=True)/past_count
    defined=~edge&valid
    d=p-np.roll(p,1,1)
    prev=valid&np.roll(valid,1,1)&(j>0)
    phase=(j-H)/np.maximum(1.,span-1)
    x[i,j,pc]=1.
    x[i,j,d.clip(-15,15)+27]=prev
    x[i,j,43+d%12]=prev
    x[i,j,55+np.rint(rel*2.).astype('i').clip(-5,5)+5]=defined
    x[:,:,66]=p/12.
    x[:,:,67]=np.sign(d)*np.log1p(abs(d))*.43*prev
    x[:,:,68]=(np.abs(d)>7)&prev
    x[:,:,69]=np.sign(d)*prev
    x[:,:,70]=(pc==pc[:,H-1:H])
    x[:,:,71]=after
    x[:,:,72]=rel.clip(-2.7,2.7)*defined
    x[:,:,73]=log.clip(-4.5,1.)*.5*defined
    x[:,:,74]=(j==H)|(j==H-1)
    x[:,:,75]=edge
    x[:,:,76]=phase.clip(-1.,1.)
    x[:,:,77]=np.exp(-abs(j-H+.5)*.33)
    x[:,:,78]=(j-H)/20.
    x[:,:,79]=span/20.
    for a,shift in enumerate((1,2,3,4,5,6,8,12)):
        k=80+4*a
        both=valid&(j>=shift)&np.roll(valid,shift,1)
        delta=p-np.roll(p,shift,1)
        x[:,:,k]=(delta==0)&both
        x[:,:,k+1]=(delta%12==0)&both
        x[:,:,k+2]=(d==np.roll(d,shift,1))&prev&np.roll(prev,shift,1)&both
        x[:,:,k+3]=np.exp(-3.*abs(log-np.roll(log,shift,1)))*both*defined*np.roll(defined,shift,1)
    # Frequency of a note / degree / interval on each side of the turn.
    # No absolute pitch or recording identifier is supplied to the evaluator.
    for k,sel in ((112,before),(120,after)):
        n=sel.sum(1,keepdims=True).clip(1)
        bins=np.zeros((b,K),'f')
        classes=np.zeros((b,12),'f')
        motion=np.zeros((b,25),'f')
        np.add.at(bins,(i,code),sel)
        np.add.at(classes,(i,pc),sel)
        dd=d.clip(-12,12)+12
        np.add.at(motion,(i,dd),sel&prev)
        x[:,:,k]=bins[i,code]/n**.7
        x[:,:,k+1]=classes[i,pc]/n**.7
        x[:,:,k+2]=motion[i,dd]/n**.7*prev
        x[:,:,k+3]=(bins>0).sum(1,keepdims=True)/n
        x[:,:,k+4]=np.sqrt((bins*bins).sum(1,keepdims=True))/n
        x[:,:,k+5]=motion[:,12:13]/n
        x[:,:,k+6]=np.sum(abs(d)*prev*sel,1,keepdims=True)/n*.25
        x[:,:,k+7]=np.sum((np.sign(d)*np.sign(np.roll(d,1,1))<0)
                            &np.roll(prev,1,1)&prev&sel,1,keepdims=True)/n
    x*=valid[:,:,None]
    return x

def predict(x,valid,w):
    y=spans.forward(x,w,valid)[...,0]
    a=valid[:,H:]
    return .30*y[:,H]+.70*(y[:,H:]*a).sum(1)/a.sum(1).clip(1)

def appraise(past,ref,valid,gaps,paths,weights=None,*,relations=False):
    """Evaluate one or many complete pitch routes per time plan."""
    draws,n,t=paths.shape
    z=np.zeros((draws,n,H+t),'i')
    g=np.ones((n,H+t),'f')
    ok=np.zeros((n,H+t),bool)
    past=np.asarray(past)[-H:]
    j=H-len(past)
    z[:,:,j:H]=(past[:,0]-ref[:,None]+R).clip(0,K-1).astype('i')
    ok[:,j:H]=True;ok[:,H:]=valid
    g[:,j:H]=past[:,3]
    g[:,H:]=gaps
    z[:,:,H:]=paths
    mask=np.broadcast_to(ok,(draws,n,H+t)).reshape(-1,H+t)
    tempo=np.broadcast_to(g,(draws,n,H+t)).reshape(-1,H+t)
    code=z.reshape(-1,H+t)
    a=features(code,tempo,mask)
    scores=predict(a,mask,spans.weights(MODEL) if weights is None else weights).reshape(draws,n)
    if not relations:return scores
    from . import recall
    relevance=recall.predict(recall.describe(code,tempo,mask),recall.weights())
    return scores,relevance.reshape(draws,n)
