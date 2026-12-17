"""Cross-phrase similarity at several motif sizes.

A single pitch does not define a motif. Compare two- to four-movement
shapes at different transpositions and speeds. Summarize *which relations*
return and which change; no note or phrase is written by this module.
"""
from __future__ import annotations
import numpy as np
from functools import lru_cache
from scipy.special import expit
from .partner import H,K
from .instrument import ROOT

MODEL='recall_1'
def summary(p,g,v):
    n,t=p.shape
    b=np.arange(n)
    lo=v.sum(-1).clip(1)
    past=np.roll(v,1,1)&v
    past[:,0]=False
    total=past.sum(-1).clip(1)
    d=np.diff(p,axis=1,prepend=p[:,:1])
    i=b[:,None]
    gap=np.diff(g,axis=1,prepend=g[:,:1])
    rep=past&(d==0)
    hist=np.zeros((n,K),'f')
    np.add.at(hist,(i,p),v)
    norm=hist/lo[:,None]
    classes=np.zeros((n,12),'f')
    np.add.at(classes,(i,p%12),v)
    classes/=lo[:,None]
    ave=np.sum(p*v,1)/lo
    span=np.max(np.where(v,p,-100),1)-np.min(np.where(v,p,100),1)
    width=np.sum((p-ave[:,None])**2*v,1)/lo
    step=(abs(d)*past).sum(1)/total
    delta=(rep.sum(1)/total)
    home=np.max(norm,1)
    fast=(abs(gap)*past).sum(1)/total
    osc=past&(np.roll(p,2,1)==p)&np.roll(past,1,1)
    x=[lo/18.,span/14.,np.sqrt(width)/6.,step/4.,delta,home,(norm>0).sum(1)/lo,
        ((abs(d)>6)&past).sum(1)/total,
        osc.sum(1)/total,fast,(classes>0).sum(1)/9.,
        ((np.sign(d)*np.sign(np.roll(d,1,1))<0)&np.roll(past,1,1)&past).sum(1)/total]
    return x,norm,classes,d,past,ave,lo

def describe(code,gap,valid):
    n,t=code.shape
    p=code.astype('i')
    b=np.arange(n)
    g=np.log2(gap.astype('f').clip(.05,2.9))
    g[:,H-1]=g[:,H-2]
    end=valid[:,H:].sum(1)+H-1
    g[b,end]=g[b,end-1]
    a,z=p[:,:H],p[:,H:]
    va,vz=valid[:,:H],valid[:,H:]
    l,lh,lc,ld,lm,la,ln=summary(a,g[:,:H],va)
    r,rh,rc,rd,rm,ra,rn=summary(z,g[:,H:],vz)
    x=l+r+[abs(b-a) for a,b in zip(l,r)]
    x.extend([(ra-la)/8.,abs(ra-la)/8.,np.minimum(lh,rh).sum(1),
              np.minimum(lc,rc).sum(1),((lh==0)*rh).sum(1),((lc==0)*rc).sum(1),
              np.sqrt(lh*rh).sum(1),np.sqrt(lc*rc).sum(1),
              (lh*rh).sum(1),(lc*rc).sum(1),abs(a[:,-1]-z[:,0])/6.,
              (a[:,-1]%12==z[:,0]%12),lh[b,z[:,0]],lc[b,z[:,0]%12],
              lh[b,p[b,end]],lc[b,p[b,end]%12]])
    for line,mask in ((ld,lm),(rd,rm)):
        hist=np.zeros((n,25),'f')
        np.add.at(hist,(b[:,None],line.clip(-12,12)+12),mask)
        hist/=mask.sum(-1,keepdims=True).clip(1)
        if line is ld:past=hist
        else:x.extend([np.minimum(hist,past).sum(1),((past==0)*hist).sum(1),
                         np.sqrt(past*hist).sum(1)])
    # Exact and near contour matches have different implications. Compare
    # log time ratios so a return at a different global tempo still counts.
    left=ld[:,None,1:]
    right=rd[:,1:,None]
    delta=abs(right-left)
    same=delta==0
    active=(right!=0)
    contour=np.sign(left)==np.sign(right)
    contrary=np.sign(left)==-np.sign(right)
    pg=g[:,:H-1][:,None,:]
    qg=g[:,H:-1][:,:,None]
    timing=qg-pg
    valid_pair=rm[:,1:,None]&lm[:,None,1:]
    melodic=same.copy()
    related=contour.copy()
    inverted=contrary.copy()
    close=delta<=2
    rhythmic=np.ones_like(same)
    joint=active&valid_pair
    for length in range(1,min(4,same.shape[1])+1):
        if length>1:
            off=length-1
            melodic=melodic[:,:-1,:-1]&same[:,off:,off:]
            related=related[:,:-1,:-1]&contour[:,off:,off:]
            inverted=inverted[:,:-1,:-1]&contrary[:,off:,off:]
            close=close[:,:-1,:-1]&(delta[:,off:,off:]<=2)
            rhythmic=rhythmic[:,:-1,:-1]&(abs(timing[:,off:,off:]-timing[:,:-off,:-off])<.49)
            active=active[:,:-1]|(right[:,off:]!=0)
            joint=valid_pair[:,:-off,:-off]&valid_pair[:,off:,off:]&active
        def share(match):
            return (match&joint).any(2).sum(1)/joint.any(2).sum(1).clip(1)
        x.extend([share(melodic),share(related),share(related&close),share(inverted)])
        if length>1:x.extend([share(melodic&rhythmic),share(related&rhythmic)])
    # Short phrases have no four-movement subsequence.
    while len(x)<77:x.append(np.zeros(n))
    return np.column_stack(x).astype('f')

@lru_cache(2)
def weights(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def predict(x,w):
    y=((x-w['mean'])/w['std']).clip(-4.,4.)
    for k in range(3):
        y=y@w['w'+str(k)]+w['b'+str(k)]
        if k<2:y*=expit(y)
    return y[:,0]
