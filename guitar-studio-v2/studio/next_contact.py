"""Distribution of remaining wait time at a closed audio edit.

Times are relative to the end of the FILE, not to a BPM estimate. There is
a separate probability of a long rest. Past IOIs and pattern recurrences
provide competing hypotheses, none of which commits a live handoff.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.special import expit,softmax
from .instrument import ROOT
from . import patience

MODEL='next_contact_1'
GRID=np.arange(65,dtype='f')*.020
BINS=len(GRID)+1
K=patience.HISTORY
STEP=.005

def envelopes(y,sr):
    """Right aligned windows of samples strictly before the time being queried."""
    mono=np.asarray(y,dtype='f')
    if mono.ndim==2:mono=mono.mean(1)
    if not len(mono):return np.zeros((1,2),'f')
    w=round(STEP*sr)
    n=len(mono)//w
    if abs(w-sr*STEP)>1.e-5:
        i=np.rint(np.arange(1+int(len(mono)/(sr*STEP)))*sr*STEP).astype(int)
        a=np.column_stack((mono*mono,np.r_[np.diff(mono)**2,0.]))
        s=np.pad(np.cumsum(a.astype('d'),axis=0),((1,0),(0,0)))
        # Avoid seeing even one sample beyond the end of any window.
        d=np.diff(s[i],axis=0)
        d[:,1]-=a[i[1:]-1,1]
        return (np.maximum(d,0.)/np.diff(i)[:,None]).astype('f')
    if not n:return np.zeros((1,2),'f')
    a=mono[:n*w].reshape(-1,w)
    return np.stack([np.mean(a*a,1),np.mean(np.diff(a,axis=1)**2,1)],1)

def energy(env,t,end):
    """Several timbre-independent observations of the sounding release."""
    integral=np.pad(np.cumsum(env.astype('d'),axis=0),((1,0),(0,0)))
    def mean(a,b):
        i=np.clip(np.floor(a/STEP+.00001).astype(int),0,len(env))
        j=np.clip(np.floor(b/STEP+.00001).astype(int),0,len(env))
        return np.log(2.e-11+(integral[j]-integral[i])/np.maximum(1,j-i)[:,None])
    ref=mean(end-1.86,end)
    chunks=[mean(a,b) for a,b in ((t,np.minimum(t+.078,end)),(end-.135,end-.040),
                                    (np.maximum(t,end-.065),end-.014),(end-.022,end),
                                    (np.maximum(end-.36,t),end))]
    return np.hstack(((chunks[0]-ref).clip(-10.,7.),
          *[(v-chunks[0]).clip(-13.,8.) for v in chunks[1:]])).astype('f')

def context(events,env,index,edits,window=K):
    t=np.array([v.t for v in events],'d')
    top=np.array([max(v.notes) for v in events])
    count=np.array([len(v.strings) for v in events])
    gains=np.array([v.gain for v in events])
    duration=np.array([v.duration for v in events])
    idx=np.array(index,int)
    end=np.array(edits,'d')
    span=np.broadcast_to(np.asarray(window,int),idx.shape)
    widths=np.full(len(t),K,int)
    widths[idx]=span
    x=patience.encode(t,top,count,gains,duration,window=widths)[idx]
    tail=energy(env,t[idx],end)
    age=np.maximum(0.,end-t[idx])
    j=idx[:,None]-np.arange(K+1)
    valid=(j>=0)&((idx[:,None]-j)<span[:,None])
    past=t[idx,None]-t[j.clip(min=0)]
    past=np.where(valid,past,np.nan)
    delta=np.diff(past)
    med=np.nanmedian(delta,1)
    level=np.column_stack([age,np.log(age+.025),med,np.log(.024+med),
          age/(.04+med),np.log(.02+np.nanmax(delta,1)),np.nanstd(delta,1),
          np.nanmean(count[j.clip(min=0)][:,:K],1)])
    return (np.hstack([x,level,tail]).astype('f'),past.astype('f'),age.astype('f'))

def hypotheses(past,age):
    """Local grid with soft matches to repeated durations or whole figures.

    Example: after long-short-long, the next start can fall a 'short'
    step from now or a whole long+short step after the previous onset.
    """
    diff=np.diff(past)
    gap=age[:,None]+GRID[None,:]
    def similarity(val):
        v=val[:,None,:]
        u=(gap[:,:,None]-v)/(.027+.049*np.clip(v,0,1.4))
        return np.where(v>.035,np.exp(-.5*u*u),0.).astype('f')
    exact=similarity(diff)
    out=[exact[:,:,:6],exact.mean(2,keepdims=True),exact.max(2,keepdims=True)]
    med=np.nanmedian(diff,1,keepdims=True)
    out.append(similarity(med*np.array([.5,1.,1.5,2.,3.,4.],'f')))
    out.append(similarity(diff[:,:1]*np.array([.5,1.5,2.,3.],'f')))
    # The last period ending one start earlier. Clock jitter averages
    # over repeated cycles when there is enough history.
    for length in (2,3,4,6,8):
        a=past[:,length-1:length]
        b=past[:,length+1:length+2]-past[:,1:2]
        out.append(similarity(b-a))
        if 2*length<=K:
            prev=past[:,length:2*length+1]-past[:,:length+1]
            v=np.mean(prev,1,keepdims=True)
            out.append(similarity(v-a))
    return np.concatenate(out,2)

@lru_cache(2)
def weights(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:return dict(z)

def scores(x,k,w):
    a=np.clip((x-w['avg'])/w['sd'],-4.,4.)
    for j in ('0','1','2'):
        h=a@w[j+'W']+w[j+'B']
        a=(a if j!='0' else 0.)+h*expit(h)
    logit=a@w['timeW']+w['timeB']
    how=a@w['pickW']+w['pickB']
    logit[:,:-1]+=(k*how[:,None]).sum(2)
    return logit

def forecast(events,y,sr,end,w=None):
    if len(events)<4:raise ValueError('Insufficient history')
    n=min(len(y),max(0,round(end*sr)))
    # A whole number of envelopes makes the feature exactly shift invariant.
    start=max(0,int(n/sr)-5)*sr
    x,h,a=_local(events,y,sr,n,start)
    return softmax(scores(x,hypotheses(h,a),weights() if w is None else w)[0])

def _local(events,y,sr,n,start):
    from dataclasses import replace
    offset=start/sr
    e=[replace(v,t=v.t-offset) for v in events[-K:]]
    return context(e,envelopes(y[start:n],sr),[len(e)-1],[(n-start)/sr])

def history_only(x):
    # Discard the elapsed time and the energy of the release. The total
    # duration model must run with no knowledge of when a cut was made.
    return np.column_stack((x[:,:-18],x[:,-16:-14],x[:,-13:-10]))

def total(events,w=None):
    x,h,a=context(events[-K:],np.zeros((1,2),'f'),[min(K,len(events))-1],
                  [events[-1].t])
    return softmax(scores(history_only(x),hypotheses(h,a),
         weights('next_total_1') if w is None else w)[0])
