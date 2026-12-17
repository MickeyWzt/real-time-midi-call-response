"""Register-sensitive pressure and timbre for finger-plucked notes.

Only relative statistics survive the separate style passage. Its waveform
and ordering never enter rendering. Conditioning is continuously interpolated
in pitch, time since attack, depth of contact and overlapping strings.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import voiced as m
from .features import mono,change_rate

MODEL='nail_1'
EXTRA=m.C*3+12
WIDTH=m.FEATURES+EXTRA
@dataclass(frozen=True)
class Touch:
    mean:tuple=()
    support:tuple=()

def motion(n,v):
    j,age,off,until,gap=m.timing(n,v)
    t=age+v[j,0]
    # Low strings, middle, treble, and chord are continuous membership
    # weights. A quiet melody may ring above an earlier bass.
    key=.72*v[:,2]+.28*v[:,3]
    role=np.exp(-.5*((key[:,None]-np.array([46.,57.,69.]))/5.2)**2).astype('f')
    role/=role.sum(1,keepdims=True).clip(.0001)
    chord=np.clip((v[:,4:5]-1.)*.71,0.,.94)
    role=np.c_[role*(1.-chord),chord]
    activation=np.zeros((n,4),'f')
    for step in range(1,min(7,len(v))):
        ind=(j-step).clip(0)
        x=t-v[ind,0];stop=x-v[ind,1]
        power=np.exp(-x.clip(.0,3.)/.49-np.clip(stop/.107,.0,9.))
        activation+=role[ind]*np.where(j>=step,power*v[ind,5],.0)[:,None]
    # A recently plucked string remains the principal reference, with a
    # smooth reduction in importance as its own release develops.
    group=role[j]+.67*activation.clip(.0,1.52)
    group/=group.sum(1,keepdims=True).clip(.01)
    env=np.exp(-np.maximum(.0,age-.026)/.036)
    ending=np.clip((off+.014)/.065,.0,1.)
    mid=np.clip((age-.054)/.092,.0,1.)
    stage=np.stack((env,(1.-env)*(1.-mid)*(1.-ending),
                mid*(1.-env)*(1.-ending),ending*(1.-env)),1)
    return (stage[:,:,None]*group[:,None,:]).reshape(n,16),np.c_[stage,group,activation].astype('f')

def summarize(a,v):
    q,_=motion(len(a),v)
    w=q*np.clip((a[:,0:1]+53.)/26.,0.,1.)
    ref=m.summarize(a,v)
    # Prior for underrepresented pitch groups is their age-appropriate
    # global mean, not a fictitious flat fret response.
    prior=np.repeat(ref[[1,2,2,3]],4,axis=0)
    n=w.sum(0)
    value=(w.T@a+9.*prior)/(n[:,None]+9.)
    return value,n

def capture(y,sr,notes):
    if len(notes)<3:return Touch()
    off=max(0,len(y)-sr*16)
    v=m.events(notes)
    v[:,0]-=off/sr;v=v[v[:,0]>=-.18]
    if len(v)<3:return Touch()
    x=change_rate(mono(y[off:]),sr,m.RATE)
    a=m.descriptors(m.power(m.waves(x,m.N,m.H)))
    values,n=summarize(a,v)
    return Touch(tuple(tuple(map(float,f)) for f in values),tuple(map(float,n)))

def features(a,v,base,style):
    x=m.features(a,v,base,'nylon')
    weight,hood=motion(len(a),v)
    local,support=summarize(a,v)
    planned=weight@style[0]
    present=weight@local
    guide=weight@(np.repeat(base[[1,2,2,3]],4,axis=0))
    return np.column_stack((x,(a-present)/m.SCALE,(planned-present)/m.SCALE,
        (planned-guide)/m.SCALE,hood)).clip(-4.,4.).astype('f')

def control(a,v,base,style,w=None):
    x=features(a,v,base,style)
    return m.predict(x,m.weights(MODEL) if w is None else w)
