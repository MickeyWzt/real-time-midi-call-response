"""Infer a partial profile for each plucked string from a chord.

The observation is shared. For each harmonic account for near collisions
with a second string and leakage from other notes still ringing. Keep only
relative magnitudes, never phase, waveform fragments or chord sequences.
"""
from functools import lru_cache
import numpy as np
from scipy import fft
from scipy.special import expit
from .partials import TIMES,P,Identity,ROOT
from .strings import TUNING

RATE=24000
SIZE=4096
K=np.arange(1,P+1,dtype=float)
MODEL='demix_1'

@lru_cache(600)
def geometry(strings):
    s,p=np.array(strings).T
    f=440.*2.**((p-69)/12.)
    hz=f[:,None]*K
    # A doubly excited partial is a different measurement from an
    # isolated peak. Mark which string has the lower harmonic index there.
    ratio=hz[:,:,None]/f
    harmonic=np.maximum(1,np.round(ratio))
    delta=np.abs(ratio-harmonic)*f
    delta+=np.eye(len(p))[:,None,:]*1.e6
    width=10.+.008*hz
    overlap=np.exp(-.5*(delta/width[:,:,None])**2)
    stronger=np.log(K[None,:,None]/harmonic).clip(-2.,2.)
    strength=(overlap*stronger).sum(2)
    max_overlap=overlap.max(2)
    count=np.minimum(2.,overlap.sum(2))*.5
    band=np.minimum(.32*f[:,None],np.maximum(10.,hz*.022+.037*f[:,None]))
    edge=hz[:,:,None]+band[:,:,None]*np.linspace(-1.,1.,17)
    idx=np.clip(np.round(edge*(SIZE/RATE)).astype('i'),1,SIZE//2-1)
    side=hz[:,:,None]+np.array([-.46,-.35,.35,.46])*f[:,None,None]
    side=np.clip(np.round(side*(SIZE/RATE)).astype('i'),1,SIZE//2-1)
    marked=np.stack([np.log(hz/640.)*.41,np.log(K[None,:]*np.ones_like(hz))*.78-1.,
                     max_overlap,strength,count, (hz>10500.).astype(float)],2)
    fixed=np.c_[(p-58.)/17.,(s-2.5)/2.5,(p-np.array(TUNING)[s]-7.)/9.,
            (p==np.array(TUNING)[s]),(s==s[0]),(s==s[-1]),np.full(len(p),(len(p)-4)*.5)]
    return idx,side,marked,fixed

@lru_cache(100)
def window(n):return np.hanning(n).astype('f')
def measure(y,strings,family):
    idx,side,marked,fixed=geometry(tuple(strings))
    size=len(strings)
    seen=[];ghost=[];known=[];weight=[]
    for a,b in TIMES:
        x=y[round(a*RATE):round(b*RATE)]
        if len(x)<.032*RATE:
            if len(seen)!=2:return None
            seen.append(seen[-1]);ghost.append(ghost[-1]);weight.append(weight[-1]);known.append(0.)
            continue
        spec=abs(fft.rfft(x*window(len(x)),SIZE))
        peak=spec[idx].max(2)
        leaked=spec[side].mean(2)
        energy=np.sqrt((peak**2).sum(1,keepdims=True)+1.e-13)
        top=max(float(np.max(energy)),.00001)
        if top<.0001:return None
        seen.append(20*np.log10(np.maximum(peak/energy,.00135)))
        ghost.append(20*np.log10(np.maximum(leaked/energy,.00135)))
        weight.append(20*np.log10(np.maximum(energy[:,0]/top,.00135)))
        known.append(1.)
    given=np.stack(seen,-1)
    noise=np.stack(ghost,-1)
    style=np.tile([*known,int(family=='steel'),int(family=='electric')],(size,1))
    global_=np.c_[fixed,np.stack(weight,1)/18.,style]
    tile=np.broadcast_to(global_[:,None,:],(size,P,len(global_[0])))
    x=np.concatenate([(given+27.)/16.,(noise+33.)/18.,marked,tile],axis=-1)
    return x.astype('f')

@lru_cache(2)
def weights(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)

def predict(x,w):
    h=x@w['a']+w['b']
    h=h*expit(h)
    context=h.reshape(len(x),-1)@w['pool']+w['mean']
    context=context*expit(context)
    z=h+context[:,None,:]@w['key']+w['k']
    for i in range(2):
        r=z*expit(z)
        pad=np.pad(r,((0,0),(1,1),(0,0)))
        local=np.concatenate([pad[:,:-2],r,pad[:,2:]],-1)
        z=z+.52*(local@w['t'+str(i)]+w['b'+str(i)])
    out=x[:,:,:3]+(z*expit(z))@w['final']+w['last']
    return (out*16.-27.).transpose(0,2,1).clip(-56.,0.)

def read(y,events,family,alone):
    frames=[];refs=[]
    for j,g in enumerate(events):
        if not (2<=len(g.strings)<=6) or g.duration<.108:continue
        if g.articulation in ('moving-chord','moving-pair'):continue
        end=min(g.t+.34,g.t+g.duration,events[j+1].t if j+1<len(events) else g.t+g.duration)
        if end-g.t<.103:continue
        a=max(0,round(RATE*g.t))
        x=measure(y[a:round(RATE*end)],g.strings,family)
        if x is None:continue
        for row,(s,p) in zip(x,g.strings):
            if (s,p) in zip(alone.strings,alone.pitch):continue
            if row[0,-7]<-1.37:continue
            frames.append(row);refs.append((s,p,g.gain,end-g.t))
    if not frames:return alone
    pred=predict(np.stack(frames),weights())
    pitch=list(alone.pitch);strings=list(alone.strings);vel=list(alone.velocity)
    magnitude=list(alone.magnitudes);known=list(alone.known)
    for s,p in sorted({r[:2] for r in refs}):
        at=[i for i,r in enumerate(refs) if r[:2]==(s,p)]
        v=np.median(pred[at],axis=0)
        if not np.isfinite(v).all():continue
        scale=float(np.clip(.46+.08*len(at),.5,.81))
        have=sum(refs[k][3]>.20 for k in at)/len(at)
        if not have:v[2]=v[1]
        strings.append(s);pitch.append(p)
        vel.append(float(np.median([refs[k][2] for k in at])))
        magnitude.append(tuple(tuple(map(float,row)) for row in v.round(3)))
        known.append((scale,scale,scale*have))
    return Identity(tuple(pitch),tuple(strings),tuple(magnitude),tuple(vel),tuple(known))
