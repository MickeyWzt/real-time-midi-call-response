"""Continuous-time guitar gesture language with a conditional phrase-ending head.

No recorded performances are consulted at inference. A recurrent distribution
represents the past. Its additional head infills towards a proposed *future*
melodic target, at variable distance. All pitches are relative to a local
centre or to the preceding pitched movement. The head can be queried on CPU.
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import expit, log_softmax

GAPS=np.array([.125,1/6,.25,1/3,.5,2/3,.75,1.,1.25,1.5,1.75,2.,2.5,3.,4.],dtype='f')
DUR=np.array([.17,.32,.49,.64,.78,.9,1.,1.19,1.54,2.25],dtype='f')
ENERGY=np.array([.43,.62,.8,.96,1.1,1.26,1.48,1.76],dtype='f')
QUAL=('','m','7','m7','maj7','sus4','sus2','5','add9','6','other')
INTERVALS=np.arange(-18,19)
DIMS=(len(GAPS),37,6,len(DUR),len(ENERGY),2,12,len(QUAL),12,5)
HEADS=('spacing','motion','strings','gate','energy','sweep','root','quality','degree','timing')
CUTS=np.cumsum(DIMS)[:-1]
WIDTH=144
GOAL=37+8+len(GAPS)
TIMES=np.array([-.105,-.047,0.,.047,.105],dtype='f')

def nearest(arr,val):
    return int(np.argmin(np.abs(arr-val)))

def vector(notes,prev,tonic,minor,dt,length,energy,position,beat,up,root=-1,q='',chordal=False):
    """Both teacher and player see identical features; units of dt and length are beats."""
    x=np.zeros(WIDTH,'f')
    top=max(notes);bass=min(notes)
    x[(top-tonic)%12]=1.
    x[12+(bass-tonic)%12]=1.
    for p in notes:x[24+(p-tonic)%12]=1.
    if prev is not None:
        x[36+max(0,min(36,top-prev+18))]=1.
        x[73+nearest(GAPS,dt)]=1.
    x[88+min(5,len(notes)-1)]=1.
    x[94+nearest(ENERGY,energy)]=1.
    if root>=0:
        x[102+(root-tonic)%12]=1.
        x[114+(QUAL.index(q) if q in QUAL else 10)]=1.
    angle=position*np.pi
    x[125:]=[(top-60)/16,(bass-53)/16,(top-bass)/20,float(minor),
             min(3.,dt)-.5,min(length,2.)-.5,energy-1.,float(prev is None),
             np.sin(angle*2),np.cos(angle*2),np.sin(angle),np.cos(angle),
             np.sin(angle/2),np.cos(angle/2),float(chordal),float(beat-.55)*2.5,
             0. if up is None else (1. if up else -1.),float(root>=0),
             min(1.5,max(-1.5, (dt-GAPS[nearest(GAPS,dt)])*7.)) if prev is not None else 0.]
    return x

def goal_hint(distance,horizon,gap_id):
    end=np.zeros(GOAL,'f')
    end[min(36,max(0,distance+18))]=1.
    end[37+min(7,max(0,horizon-2))]=1.
    end[45+gap_id]=1.
    return end

class Musician:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:
            self.w={k:z[k] for k in z.files}
        self.width=self.w['h0'].shape[0]
    def step(self,x,state=None):
        w=self.w
        h=x@w['w']+w['b']
        h=h*expit(h)
        if state is None:state=(np.zeros_like(h),np.zeros_like(h))
        states=[]
        for i in range(2):
            p=str(i)
            a=h@w['x'+p]+w['i'+p]
            h=state[i]
            b=h@w['h'+p]+w['j'+p]
            rx,zx,nx=np.split(a,3,axis=-1)
            rh,zh,nh=np.split(b,3,axis=-1)
            u=np.tanh(nx+expit(rx+rh)*nh)
            h=u+expit(zx+zh)*(h-u)
            states.append(h)
        return tuple(states), h@w['out']+w['offset']
    def shape(self,h,hint):
        w=self.w
        x=np.concatenate([h,hint],-1)@w['shape']+w['bias']
        return (x*expit(x))@w['goal']+w['constant']
    def heads(self,z):
        return {k:log_softmax(y,axis=-1) for k,y in zip(HEADS,np.split(z,CUTS,axis=-1))}

@lru_cache(2)
def artist(name='dialogue'):
    return Musician(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'))
