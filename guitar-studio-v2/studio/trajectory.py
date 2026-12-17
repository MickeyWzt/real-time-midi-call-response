"""Continuous phrase planning conditioned by played gestures and future harmony.

The prior learns joint changes in register, density, timbral weight and dynamic
contour across a phrase. It operates on control curves, not waveform or note
retrieval. An independent note-level model and physical player realize them.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.special import expit
from .spans import GAPS
from .instrument import ROOT
from .phrasing import encode_context

HISTORY=20
K=6
TAGS=31
SIZE=K*4+3
COND=K*12+7
FREQ=np.array([1.,2.,4.,8.,16.,32.],dtype='f')*np.pi

def describe(a,valid,n,beats,vertical):
    """Shared features for performance analysis and training.

    The median played register is the reference. No feature contains
    pitch, velocity, duration or string count of any future movement.
    """
    b,t=valid.shape
    # Inter-onset interval at t[-1] touches the hidden first event. Do not
    # leak it in training or create an imaginary release rest at playback.
    gaps=GAPS[a[:,:,4].astype(int)]
    ok=np.isfinite(gaps)&valid
    ok[:,-1]=False
    pace=np.nanmedian(np.where(ok,gaps,np.nan),axis=1)
    center=np.rint(np.nanmedian(np.where(valid,a[:,:,0],np.nan),axis=1)).astype('i')
    top=a[:,:,0]
    bass=a[:,:,1]
    pitch=(top-center[:,None]).astype('i')
    steps=np.diff(top,axis=1,prepend=top[:,:1])
    steps=np.where(np.roll(valid,1,axis=1),steps,0.)
    width=a[:,:,2]
    x=np.zeros((b,t,TAGS),'f')
    i,j=np.ogrid[:b,:t]
    x[i,j,pitch%12]=1.
    x[:,:,12]=np.clip(pitch/8.,-2.4,2.4)
    x[:,:,13]=np.clip(steps/5.,-2.4,2.4)
    x[:,:,14]=np.sign(steps)
    x[:,:,15]=(top-bass)/13.
    x[:,:,16]=(width-1.)/3.5
    x[:,:,17]=width>2.
    x[:,:,18]=np.log(np.maximum(.05,gaps)/pace[:,None])
    x[:,:,19]=a[:,:,5]-.8
    x[:,:,20]=a[:,:,6]-1.
    x[:,:,21]=a[:,:,7]
    x[:,:,22]=a[:,:,9]*6.
    x[:,:,23]=(steps==0.)
    x[:,:,24]=(top==top[:,-1:])
    phase=a[:,:,3]-a[:,-1:,3]
    x[:,:,25]=np.sin(2*np.pi*phase);x[:,:,26]=np.cos(2*np.pi*phase)
    x[:,:,27]=(np.arange(t)-t+1)/t
    x[:,:,28]=a[:,:,12]
    x[:,:,29]=a[:,:,11]
    x[:,:,30]=1.
    x[:,-1,[18,19,22]]=0.
    x*=valid[:,:,None]
    # Project context chord notes into the same relative register as notes.
    rot=np.take_along_axis(vertical,(np.arange(12)+center[:,None,None])%12,axis=2)
    p=np.empty((b,COND),'f')
    p[:,:K*12]=rot.reshape(-1,K*12)
    p[:,-7:]=np.column_stack([(center-59)/16.,np.log(pace/.51),np.log(n/10),
                np.log(beats/(pace*n)),a[:,-1,8]-.55,(top[:,-1]-center)/7.,valid.sum(-1)/t])
    return x,p,center

def time_embed(t):
    wave=np.atleast_1d(t).astype('f')[:,None]*FREQ
    return np.concatenate([np.cos(wave),np.sin(wave)],axis=1)

def silu(x):return x*expit(x)

def context(x,p,w):
    z=silu(x@w['in']+w['ib'])
    mask=x[:,:,-1:]
    z*=mask
    for i,d in enumerate([1,2,4,8]):
        a,b=w['k'+str(i)]
        h=z@b+w['kb'+str(i)]
        h[:,d:]+=z[:,:-d]@a
        z=(z+silu(h))*mask
    mean=z.sum(1)/mask.sum(1).clip(1.)
    whole=np.concatenate([z[:,-1],mean,p],1)
    return silu(whole@w['ctx']+w['cb'])

def velocity(y,clock,h,w):
    t=time_embed(clock)
    if len(t)==1:t=np.repeat(t,len(y),axis=0)
    z=np.concatenate([y,t,h],axis=1)
    z=silu(z@w['cond']+w['bias'])
    for i in range(3):
        z=z+.52*silu(z@w['a'+str(i)]+w['b'+str(i)])
    return z@w['out']+w['ob']

def flow(x,p,noise,w,steps=9):
    h=context(x,p,w)
    current=noise.copy()
    step=1./steps
    # Explicit midpoint integration. Every candidate uses the same
    # step count and a fresh deterministic seed within that conversation.
    for j in range(steps):
        u=velocity(current,j*step,h,w)
        v=velocity(current+u*(step*.5),(j+.5)*step,h,w)
        current+=step*v
    return current*w['std']+w['mean']

@lru_cache(2)
def weights(name='arc'):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def plans(events,intent,history,paths,beats,density,rng,name='arc'):
    n=len(paths)
    prefix=encode_context(events,intent,history,HISTORY)
    if len(prefix)<2:
        prefix=np.concatenate([prefix,prefix],axis=0)
    a=np.repeat(np.pad(prefix,((HISTORY-len(prefix),0),(0,0)),mode='edge')[None,:,:],n,axis=0)
    valid=np.tile(np.arange(HISTORY)>=HISTORY-len(prefix),(n,1))
    vertical=np.zeros((n,K,12),'f')
    for i,choices in enumerate(paths):
        for j in range(K):
            key=min(len(choices)-1,int((j+.5)/K*len(choices)))
            vertical[i,j,list(choices[key].notes)]=1.
    count=np.round(beats/density).clip(3.,23.)
    x,p,center=describe(a,valid,count,np.full(n,beats),vertical)
    noise=rng.normal(size=(n,SIZE)).astype('f')
    field=flow(x,p,noise,weights(name))
    return field,center
