"""A contrastive listener for proposed musical continuations.

An auxiliary compatibility score. No selected candidate is called a
'human preference'. The training task is to tell a performed continuation
from a plausible but displaced one, at a given harmonic and rhythmic centre.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import spans
from .phrasing import encode_context,encode_idea

NAME='relation_1'
N=19
D=92
T=N*2
INTERVALS=np.arange(-12,13)

def tokens(a,valid):
    b,t,_=a.shape
    x=np.zeros((b,t,D),'f')
    i,j=np.ogrid[:b,:t]
    reg=np.rint(np.nanmedian(np.where(valid[:,:N],a[:,:N,0],np.nan),axis=1))[:,None].astype('i')
    line=a[:,:,0].astype('i')
    base=a[:,:,1].astype('i')
    # Timbre and recording gain cannot be rewarded directly. Keep gesture
    # level relative to its own segment, and mask estimates at the join.
    prev=np.concatenate([line[:,:1],line[:,:-1]],1)
    disp=line-prev
    size=a[:,:,2]
    gap=spans.GAPS[a[:,:,4].astype('i')]
    steps=(line-reg)
    lane=(a[:,:,2]>2.5)&(a[:,:,10]>=0)
    pc=np.where(lane,a[:,:,10].astype('i'),line)
    x[i,j,(line-reg)%12]=1.
    x[i,j,12+(pc-reg)%12]=1.
    x[i,j,24+np.clip(disp,-12,12)+12]=1.
    x[i,j,49+a[:,:,4].astype('i')]=1.
    x[i,j,64+np.clip(size.astype('i')-1,0,3)]=1.
    x[:,:,68]=np.clip(steps/9.,-2.,2.)
    x[:,:,69]=np.clip(disp/6.,-2.,2.)
    x[:,:,70]=line==line[:,N-1:N]
    x[:,:,71]=pc%12==pc[:,N-1:N]%12
    x[:,:,72]=np.log(gap/.5)
    x[:,:,73]=np.clip(a[:,:,5]-.75,-.6,.65)
    x[:,:,74]=np.clip(a[:,:,6]-1.,-.7,.7)*1.72
    x[:,:,75]=j>=N
    x[:,:,76]=np.sign(disp)
    x[:,:,77]=np.tanh((j-N)*.17)
    x[:,:,78]=valid
    x[:,:,79]=1./np.maximum(1,abs(j-N+.5))
    x[:,:,80]=(line-base)/21.
    x[:,:,81]=disp==0
    x[:,:,82]=np.abs(disp)>6.
    # How much did this exact note, harmonic anchor or rhythm matter in
    # the preceding thought? The history of each answer evolves internally.
    edge=((j==N-1)|(~np.roll(valid,-1,axis=1))|(j==T-1))
    for mask,offset in ((valid&(j<N),83),(valid&(j>=N),86)):
        same=mask[:,None,:]
        n=np.maximum(1,mask.sum(1)[:,None])
        x[:,:,offset]=(((line[:,:,None]==line[:,None,:])&same).sum(2)/n)
        x[:,:,offset+1]=((((pc[:,:,None]-pc[:,None,:])%12==0)&same).sum(2)/n)
        x[:,:,offset+2]=(((gap[:,:,None]==gap[:,None,:])&same&~edge[:,None,:]).sum(2)/n)*(~edge)
    x[:,:,89]=np.where(disp!=0,np.sign(disp)*np.log1p(abs(disp))*.48,0.)
    x[:,:,90]=(j-N)/N
    x[:,:,91]=(j==N-1)|(j==N)
    bad=~np.roll(valid,1,axis=1);bad[:,0]=True
    x[:,:,24:49]*=~bad[:,:,None]
    for k in [69,76,81,82,89]:x[:,:,k]*=~bad
    # The last inter-onset interval of each turn has no observable value.
    x[:,:,49:64]*=~edge[:,:,None]
    x[:,:,72:74]*=~edge[:,:,None]
    x*=valid[:,:,None]
    return x

def predict(x,mask,w):
    y=spans.forward(x,w,mask)[...,0]
    # Read out the entire continuation plus the boundary token.
    return (.61*y[:,N]+.39*(y[:,N:]*mask[:,N:]).sum(1)/mask[:,N:].sum(1))

def judge(events,intent,context,choices):
    if len(events)<3 or intent.support:return np.zeros(len(choices),'f')
    prefix=encode_context(events,intent,context,N)
    a=np.zeros((len(choices),T,25),'f')
    mask=np.zeros((len(choices),T),bool)
    a[:,N-len(prefix):N]=prefix
    mask[:,N-len(prefix):N]=True
    for i,row in enumerate(choices):
        z=encode_idea(row[:N],intent.pulse)
        a[i,N:N+len(z)]=z;mask[i,N:N+len(z)]=True
    return predict(tokens(a,mask),mask,spans.weights(NAME))
