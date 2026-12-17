"""A conditional flow for joint timing, strength and release trajectories.
No MIDI velocity lookup or independent note jitter in this model. Inputs are
a written sequence of guitar movements and measured style of the last phrase.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit

DEPTH=4
STEPS=7
MODEL='nuance_1'
ROOT=Path(__file__).resolve().parents[1]

def tendencies(errors,levels,gates):
    # Clock deviation is calculated on adjacent intervals rather than
    # absolute timestamp. A previous pause must not elongate the new phrase.
    e=np.asarray(errors)
    lo=np.asarray(levels)
    g=np.array(gates)
    timing=float(np.median(abs(e))) if len(e) else .016
    trend=float(np.mean(np.clip(e,-.05,.05))) if len(e) else .0
    dyn=float(np.median(abs(lo-np.median(lo)))) if len(lo)>2 else .195
    gate=float(np.median(g)) if len(g) else .82
    short=float(np.mean(g<.57)) if len(g) else .20
    return (np.clip(timing/.021,.1,2.3)-.8,np.clip(trend/.012,-1.6,1.6),
            np.clip(dyn/.255,.15,2.3)-.8,np.clip((gate-.84)*2.72,-1.65,1.35),2.*short-.50)

def describe(position,gap,top,width,up,tempo,style):
    q=np.asarray(position)
    high=np.asarray(top,dtype=float)
    w=np.asarray(width)
    reach=np.diff(high,prepend=high[0])
    next_pitch=np.diff(high,append=high[-1])
    last=np.r_[gap[0],gap[:-1]]
    vel=np.array(up)
    phase=2.*np.pi*q
    return np.c_[np.ones(len(q)),np.cos(phase),np.sin(phase),np.cos(2*phase),
              np.sin(phase*.25),np.cos(phase*.25),np.cos(phase*.5),
              np.clip(np.log(np.maximum(.09,gap)),-1.95,1.75),
              np.clip(np.log(np.maximum(.09,last)),-1.95,1.75),
              (high-59)/16.,(high-high.mean())/9.,
              (w-2.7)/2.8,(w==1),(w>=3),vel,(vel==0),
              (reach==0),(next_pitch==0),np.clip(reach/6.,-1.87,1.87),
              np.clip(next_pitch/6.,-1.87,1.87),np.abs(reach).clip(0,15)/10.,
              np.full(len(q),np.log(tempo/.54)*1.8),np.tile(style,(len(q),1))].astype('f')

@lru_cache(3)
def weights(model=MODEL):
    with np.load(ROOT/'models'/(model+'.npz'),allow_pickle=False) as f:
        return dict(f)

def vector(field,z,t,w):
    # Axis -2 is time (or the strings of a single sweep). A leading
    # dimension can contain independent strokes of the same width.
    a=np.float32(float(t)*2.-1.)
    u=np.empty((*z.shape[:-1],w['start'].shape[0]),'f')
    u[..., :field.shape[-1]]=field
    u[...,field.shape[-1]:-3]=z
    u[..., -3:]=(a,a*a,np.sin(np.float32(np.pi)*a))
    h=u@w['start']+w['bias']
    n=h.shape[-1]
    local=np.empty((*h.shape[:-1],n*3),h.dtype)
    for i in range(DEPTH):
        step=1 if i%2==0 else 2
        r=h*expit(h)
        local[..., :step,:n]=0
        local[..., step:,:n]=r[..., :-step,:]
        local[..., n:n*2]=r
        local[..., -step:,n*2:]=0
        local[..., :-step,n*2:]=r[..., step:,:]
        h=h+.62*(local@w['layer'+str(i)]+w['offset'+str(i)])
    return (h*expit(h))@w['out']+w['last']

def perform(x,noise,w,steps=STEPS):
    z=np.array(noise,dtype='f',copy=True)
    for k in range(steps):
        v=vector(x,z,k/steps,w)
        mid=z+(.5/steps)*v
        z+=vector(x,mid,(k+.5)/steps,w)/steps
    return z

def realize(moves,chosen,events,intent,seed):
    f=intent.feel
    n=len(moves)
    pos=np.array([m.pos for m in moves])
    gaps=np.array([m.gap for m in moves])
    pitches=[max(p for _,p in choice) for choice in chosen]
    width=[len(choice) for choice in chosen]
    levels=np.log(np.maximum(.1,[g.gain for g in events]))/.71
    gate=[g.duration/max(.076,b.t-g.t) for g,b in zip(events,events[1:])]
    style=tendencies(f.residual,levels,gate)
    # Up/down cues only for actual strokes. Single-note picks never
    # inherit directions from the chord class.
    up=[(1 if m.up else -1) if k>=3 and m.up is not None else 0 for k,m in zip(width,moves)]
    x=describe(pos,gaps,pitches,width,up,f.local,style)
    rng=np.random.default_rng([49179,int(seed),intent.turn])
    z=perform(x,rng.normal(size=(n,3)),weights())
    # Separate transport of the phrase as a whole from local expression.
    t=np.arange(n)
    residual=z[:,0].astype(float)
    if n>2:
        fit=np.polyfit(pos,residual,1)
        residual-=np.polyval(fit,pos)
    scale=float(np.clip(.48+f.spread/.039,.51,1.18))
    delay=np.clip(residual*.022*scale,-.040,.040)
    delay*=np.minimum(1.,(gaps*f.local)/.25)
    db=np.clip((z[:,1]-np.mean(z[:,1]))*.38,-.68,.55)
    gate_ratio=np.clip(.91+.29*z[:,2],.19,1.31)
    return delay,db,gate_ratio
