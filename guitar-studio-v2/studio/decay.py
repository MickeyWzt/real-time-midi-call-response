"""Attack-to-release dynamics normalized to the duration of each sweep.

All style information is averaged across gestures in the source. A soft
assignment separates sustained and stopped strokes at several spans and
depths without retaining notes or recutting sound. Correction is applied
to a new performance and leaves its phases and onset times untouched.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy import ndimage
from . import voiced as m,resound
from .features import mono

N=7
D=6
CUTS=np.array([0,2,5,8,11,15])
K=N*D
MODEL='decay_1'

@dataclass(frozen=True)
class Arc:
    table:tuple=()
    weight:tuple=()
    center:tuple=()
    count:int=0

def times(v):
    t=v[:,0].astype(float)
    d=np.diff(t,append=t[-1]+max(.1,v[-1,1])).clip(.072,1.75)
    # A fixed attack slot. The other probes stay off the neighbouring
    # pluck, even at strumming intervals well below a quarter second.
    begin=np.minimum(.028,.20*d)
    late=np.maximum(begin+.01,d-np.minimum(.033,.24*d))
    at=np.linspace(begin,late,N,axis=1)
    return t[:,None]+at,d

def detail(x,sr):
    stride=sr//m.RATE
    z=m.waves(mono(x),stride*m.N,stride*m.H)
    p=m.power(z)
    k=m.BINS[CUTS]
    bands=np.add.reduceat(p,k,axis=1)[:,:-1]
    a=ndimage.uniform_filter1d(bands.astype('d'),3,axis=0,mode='nearest').clip(min=1.e-10)
    level=m.db(a.sum(1,keepdims=True))
    h=np.column_stack([level-np.percentile(level,91),m.db(a)-level])
    return z,h.astype('f')

def observe(h,v):
    t,gap=times(v)
    idx=(t/(m.H/m.RATE)).clip(0.,len(h)-1.)
    # Slightly wider smoothing at the back of a note.
    cuts=h[np.rint(idx).astype(int)]
    right=v[:,1].clip(.035,1.9)
    z=np.clip(v[:,5],.14,2.6)
    desc=np.column_stack((np.log(gap/.31),np.log(right/gap).clip(-1.65,.28),
         (v[:,4]-3.)*.52,(v[:,3]-51.)*.088,(v[:,2]-63.)*.088,v[:,6],
         np.log(z),np.clip(v[:,7],0.,.09)*34.,v[:,8]))
    return cuts.astype('f'),desc.astype('f')

@lru_cache(1)
def grid():
    d,h,w=np.meshgrid([-.78,.0,.75],[-.90,-.05],[-.51,.82],indexing='ij')
    return np.stack([d,h,w],-1).reshape(-1,3).astype('f')

def association(x):
    key=x[:,:3]
    diff=(key[:,None,:]-grid()[None,:,:])/np.asarray([.48,.42,.76],'f')
    a=np.exp(-.5*np.sum(diff**2,2))
    return a/np.maximum(.00001,a.sum(1,keepdims=True))

def summary(cuts,desc):
    a=association(desc)
    w=desc[:,8].clip(.22,1.)*(cuts[:,0,0]>-28.)
    a=a*w[:,None]
    if w.sum()<.01:return None
    u=cuts.reshape(len(cuts),-1)
    avg=w@u/w.sum()
    return (a.T@u+1.35*avg)/(a.sum(0)[:,None]+1.35),a.sum(0),avg

def stamp(x,sr,v):
    if len(v)<4:return Arc()
    z,h=detail(x,sr)
    cuts,meta=observe(h,v)
    full=np.r_[np.diff(v[:,0])>.098,False]
    if full.sum()<3:return Arc()
    a=summary(cuts[full],meta[full])
    if a is None:return Arc()
    table,weight,center=a
    return Arc(tuple(tuple(map(float,row)) for row in table),tuple(map(float,weight)),
              tuple(map(float,center)),int(full.sum()))

def capture(x,sr,notes):
    if len(notes)<4:return Arc()
    off=max(0,len(x)-sr*16)
    v=m.events(notes);v[:,0]-=off/sr
    v=v[v[:,0]>=-.15]
    return stamp(x[off:],sr,v)

def inputs(cuts,meta,arc):
    table=np.asarray(arc.table,'f');weight=np.asarray(arc.weight,'f')
    a=association(meta)
    heard=a@table
    center=np.asarray(arc.center,'f')
    present=summary(cuts,meta)
    base=cuts.reshape(len(cuts),K)
    if present is None:present=(np.zeros_like(table),weight,center)
    norm=np.tile(np.asarray([9.,12.,10.,11.,13.,16.],'f'),N)
    h=np.concatenate([(base-heard)/norm,(base-a@present[0])/norm,
                (heard-center)/norm,np.broadcast_to((center-present[2])/norm,base.shape),
                base/norm,meta,(a@weight)[:,None]/5.,np.r_[meta[1:,0],0.][:,None],
                np.r_[0.,meta[:-1,0]][:,None]],axis=1)
    return h.clip(-6.,6.).astype('f')

@lru_cache(3)
def weights(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as f:
        return dict(f)

def predict(x,w=None):
    if w is None:w=weights()
    h=((x-w['center'])/w['scale']).clip(-4.,4.)
    for j in range(3):
        h=h@w['w'+str(j)]+w['b'+str(j)]
        if j<2:h=h*expit(h)
    return h.reshape(-1,N,D)

def interpolate(t,v,delta):
    at,_=times(v)
    shape=delta.reshape(-1,D)
    db=np.stack([np.interp(t,at.ravel(),y) for y in shape.T],axis=1).astype('f')
    return ndimage.gaussian_filter1d(db,1.95,axis=0,mode='nearest')

def render(x,sr,v,style,w=None,level=.83,color=.76):
    if not style.table or len(v)<4:return x
    z,h=detail(x,sr)
    now,meta=observe(h,v)
    correction=predict(inputs(now,meta,style),w)
    # Preserve long open strings, the shape of intentional rests,
    # and a player's deliberate difference in presentation.
    t=np.arange(len(h),dtype='f')*m.H/m.RATE
    reliable=np.clip((h[:,:1]+46.)/19.,.0,1.)*min(1.,style.count/7.)
    rising=np.clip((t-v[0,0]+.006)/.023,.0,1.)[:,None]
    end=v[-1,0]+min(v[-1,1],.54)
    falling=np.clip((end+.042-t)/.095,.0,1.)[:,None]
    correction[-1]*=.47
    db=interpolate(t,v,correction)*reliable*rising*falling
    gain=5.8*np.tanh(db[:,:1]*(level/5.8))
    # Smoothly interpolate the broad spectral controls and undo any
    # overall energy change caused by timbre alone.
    centers=np.sqrt(m.EDGES[CUTS[:-1]]*m.EDGES[CUTS[1:]])
    phi=np.asarray([np.interp(np.log(m.HZ),np.log(centers),row) for row in np.eye(D-1)],'f')
    col=5.5*np.tanh((db[:,1:]@phi)*np.float32(color/5.5))
    plan=np.c_[gain,col,np.zeros((len(z),m.S),'f')]
    return resound.render(x,sr,(z,m.power(z),h,plan),1.,(1.,1.,.0))
