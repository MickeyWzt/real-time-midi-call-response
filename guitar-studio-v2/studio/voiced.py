"""Phase-preserving acoustic correction conditioned on a different performance.

The reference retains no samples, note order, exact pitch or phase. It is a
table of contact, sustain and release statistics. The control network sees
the newly sounded strings and a description of their intended note motion.
"""
from __future__ import annotations
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from scipy import ndimage,fft
from scipy.special import expit
from .features import mono,change_rate
from .instrument import ROOT

MODEL='voiced_1'
RATE=24000
N=1024
H=192
EDGES=np.array([43.,139.,210.,310.,442.,605.,830.,1150.,1550.,2090.,2840.,3900.,5280.,7350.,9880.,11480.])
HZ=np.sqrt(EDGES[:-1]*EDGES[1:])
BINS=np.rint(EDGES*(N/RATE)).astype(int)
B=len(HZ)
SHAPES=BINS[::3]
WIDTHS=np.diff(SHAPES)
S=len(WIDTHS)
ACTIONS=18
C=B+1+S
FEATURES=C*7+ACTIONS
DILATIONS=(1,2,4,8,16,2)
SCALE=np.r_[10.,np.full(B,16.),np.full(S,6.)].astype('f')

@dataclass(frozen=True)
class Stamp:
    values:tuple=()
    count:int=0

def events(notes):
    return np.asarray([(g.t,max((g.duration,*g.string_hold)),max(g.notes),min(g.notes),
                        len(g.notes),g.gain,0. if g.up is None else 1. if g.up else -1.,
                        g.spread,g.confidence) for g in notes],dtype='f')

@lru_cache(4)
def window(n):return np.sqrt(np.hanning(n)).astype('f')

def waves(x,n,hop):
    y=np.pad(x,(n//2,n//2))
    view=np.lib.stride_tricks.sliding_window_view(y,n)[::hop]
    return fft.rfft(view*window(n),axis=1)

def power(z):
    q=z[:,:N//2+1]
    return q.real*q.real+q.imag*q.imag

def db(q):return np.float32(10.)*np.log10(np.maximum(q,1.e-14))

def density(p):
    p=p[:,:SHAPES[-1]]
    total=np.add.reduceat(p,SHAPES[:-1],axis=1)
    mag=np.add.reduceat(np.sqrt(p),SHAPES[:-1],axis=1)
    return db(np.clip(mag*mag/np.maximum(1.e-12,total)/WIDTHS,.003,1.)).astype('f')

def descriptors(p):
    # Broad bands leave the pitch to the instrument. Density measures the
    # concentration of energy within a wider region, independent of level.
    b=np.add.reduceat(p,BINS,axis=1)[:,:-1]
    b=ndimage.uniform_filter1d(b,3,axis=0,mode='nearest').clip(min=1.e-13)
    total=b.sum(1)
    level=db(total)
    peak=float(np.percentile(level,90))
    relative=np.clip(level-peak,-72.,15.)
    tonal=db(b)-level[:,None]
    texture=density(p)
    return np.column_stack([relative,tonal.clip(-74.,0.),texture]).astype('f')

def timing(n,v):
    t=np.arange(n,dtype='f')*np.float32(H/RATE)
    index=(np.searchsorted(v[:,0],t,side='right')-1).clip(0,len(v)-1)
    age=t-v[index,0]
    release=age-v[index,1]
    gap=np.diff(v[:,0],append=v[-1,0]+v[-1,1]).clip(.043,4.)[index]
    until=np.where(index<len(v)-1,gap-age,2.)
    return index,age,release,until,gap

def summarize(a,v):
    # All bin statistics are unordered, and no excitation can be recovered.
    j,age,off,next_note,gap=timing(len(a),v)
    live=(a[:,0]>-32.)&(age>=0.)
    if live.sum()<12:live=a[:,0]>-50.
    if not np.any(live):return np.zeros((4,C),'f')
    sets=(live,(age>=.0)&(age<.048)&live,
          (age>.083)&(off<-.012)&live,
          ((off>-.014)&(off<.126)&(next_note>.016)&(a[:,0]>-55.)))
    vals=[]
    for s,sel in enumerate(sets):
        if sel.sum()<6:sel=live
        x=a[sel]
        t=np.mean(x,axis=0)
        if s==0:t[0]=float(np.ptp(np.percentile(x[:,0],[21,89])))
        vals.append(t)
    return np.asarray(vals,'f')

def inspect(y,sr,notes):
    if len(notes)<2:return Stamp()
    off=max(0,len(y)-sr*16)
    a=events(notes)
    a[:,0]-=off/sr
    a=a[a[:,0]>=-.18]
    if len(a)<2:return Stamp()
    raw=change_rate(mono(y[off:]),sr,RATE)
    z=summarize(descriptors(power(waves(raw,N,H))),a)
    return Stamp(tuple(tuple(map(float,row)) for row in z),len(a))

def features(a,v,ref,family):
    n=len(a);j,age,off,next_note,gap=timing(n,v)
    q=v[j]
    style=np.asarray(ref,'f')
    observed=summarize(a,v)
    index=np.where(age<.058,1,np.where(off>-.013,3,2))
    planned=style[index]
    base=observed[index]
    level=np.asarray(np.r_[0.,np.full(B,-23.),np.full(S,-4.)],'f')
    diff=np.empty_like(a)
    diff[1:]=np.clip(a[1:]-a[:-1],-18.,18.);diff[0]=0.
    x=np.empty((n,FEATURES),'f')
    x[:,:C*7]=np.concatenate([(a-level)/SCALE,diff/SCALE,(a-base)/SCALE,
           (planned-level)/SCALE,(planned-base)/SCALE,
           np.broadcast_to((style[0]-level)/SCALE,(n,C)),
           np.broadcast_to((style[0]-observed[0])/SCALE,(n,C))],axis=-1)
    x[:,C*7:]=np.column_stack([np.clip(age*4.,-.5,2.),
        np.exp(-.5*(age/.018)**2),np.exp(-.5*((age-.048)/.036)**2),
        np.clip(off*7.,-1.7,1.7),np.exp(-.5*(off/.044)**2),np.exp(-.5*(next_note/.037)**2),
        (q[:,2]-60.)/13.,(q[:,3]-53.)/13.,(q[:,4]-2.5)/2.,
        np.log(q[:,5].clip(.16,2.4))*2.4,q[:,6],q[:,7]*22.,
        np.log(gap/.31),np.log(q[:,1].clip(.032,3.)/.3),
        np.log(q[:,1].clip(.032,3.)/gap),
        np.tile([float(family==f) for f in ('steel','nylon','electric')],(n,1))])
    return x.clip(-4.,4.)

def teaching(a,b,v):
    j,age,off,next_note,gap=timing(len(a),v)
    target=b-a
    # A mis-detected grace note in weak labels should not teach an extreme
    # gain curve. Suppress silent, out-of-band and low-confidence targets.
    ref=np.clip((np.minimum(a[:,0],b[:,0])+48.)/32.,.0,1.)
    w=ref*(.55+.45*v[j,8].clip(0.,1.))
    w*=1.+.38*np.exp(-.5*((age-.037)/.041)**2)
    dbs=np.minimum(a[:,1:1+B]+a[:,:1],b[:,1:1+B]+b[:,:1])
    color=np.clip((dbs+70.)/30.,.03,1.)
    grain=color.reshape(-1,S,3).mean(-1)
    weights=w[:,None]*np.column_stack([np.ones(len(w)),color,grain])
    return target.astype('f'),weights.astype('f')

@lru_cache(2)
def weights(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as ar:return dict(ar)

def predict(x,w):
    h=x@w['i']+w['ib']
    for j,step in enumerate(DILATIONS):
        k=str(j)
        a=h-h.mean(-1,keepdims=True)
        a/=np.sqrt((a*a).mean(-1,keepdims=True)+1.e-5)
        n=a.shape[-1]
        z=np.zeros((len(a),3*n),'f')
        z[step:,:n]=a[:-step];z[:,n:2*n]=a;z[:-step,2*n:]=a[step:]
        r,s=np.split(z@w[k+'w']+w[k+'b'],2,-1)
        h=h+(r*expit(s))@w[k+'o']+w[k+'t']
    return h@w['out']+w['bias']
