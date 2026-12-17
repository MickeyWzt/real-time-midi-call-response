"""Conditional stopping-time and pressure dispersion of the fretting hand.

The direction and identity of the earlier releases are decided by the
six-string density model. Here we calibrate how far the positions of a
single brush can separate. Both constraints and measurements are in
real seconds; no release may reach through another strike on its string.
"""
import numpy as np
from pathlib import Path
from functools import lru_cache
from scipy.special import expit,ndtr
from . import release_field

MODEL='fret_pressure_1'
Q=np.array([.04,.13,.25,.38,.5,.62,.75,.87,.96],'f')
N=len(Q)
@lru_cache(2)
def load(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz')) as z:return dict(z)

def predict(x,w=None):
    if w is None:w=load()
    a=((x-w['mu'])/w['sd']).clip(-3.4,3.4)
    for i in range(3):
        h=a@w[f'w{i}']+w[f'b{i}']
        a=h*expit(h) if i!=2 else h
    return np.sort(a.reshape(-1,2,N),-1)

def physical(q):
    return (np.exp(q[...,0,:]).clip(.007,.66)-.006,np.exp(q[...,1,:]).clip(.77,24.)-.75)

def decode(x,seed,turn):
    rng=np.random.default_rng([int(seed),int(turn),16462])
    q=predict(x)
    # The degree of independence between neighbouring fingers changes
    # smoothly during a phrase. A different repeated action is drawn
    # from the same conditional range of motion.
    v=rng.standard_normal((len(q),2))
    for j in range(1,len(v)):v[j]=.27*v[j-1]+.963*v[j]
    v[:,1]=.29*v[:,0]+.957*v[:,1]
    u=ndtr(v*.906).clip(.08,.93)
    timing,amplitudes=physical(q)
    gather=lambda s,col:np.array([np.interp(a,Q,b) for a,b in zip(u[:,col],s)])
    return gather(timing,0),gather(amplitudes,1)

def project(lifted,drive,minimum,maximum,field,spread,pressure,thumb,low_finger):
    # Only move an upper voice forward if its own string is available.
    # A bass thumb may be playing across intervening high-string contacts.
    if len(lifted)<2:return lifted,drive
    base=float(np.percentile(lifted,80.))
    delta=lifted-base
    # Share rank with predicted force, not a fixed low-to-high pattern.
    relative=np.log(drive.clip(.083,2.3))
    bias=np.log(np.maximum(.005,lifted)/base)+.244*field[:,0]+.042*relative
    if thumb and low_finger:bias[0]+=min(.22,.061+abs(field[0,0])*.29)
    if np.ptp(bias)>.0001:
        pos=bias-np.percentile(bias,80.)
        limit=min(.89*base,.56)
        extent=min(limit,.22*np.ptp(lifted)+.78*spread)
        goal=base+pos*extent/np.ptp(bias)
        upper=np.minimum(maximum,base+min(.131,.44*base))
        result=goal.clip(minimum,upper)
        short=max(.0,extent-np.ptp(result))
        if short>0 and np.ptp(pos)>.0001:
            result-=np.clip((pos.max()-pos)/np.ptp(pos),0,1)**2*short
        lifted=np.maximum(minimum,np.minimum(maximum,result))
    if np.ptp(relative)>.022:
        aimed=np.clip(.21*np.ptp(relative)+.79*pressure/8.68589,.068,2.56)
        rel=(relative-np.mean(relative))*aimed/max(.04,np.ptp(relative))
        drive=np.exp(rel)
        drive=(drive/np.sqrt(np.mean(drive**2))).clip(.091,2.19)
    return lifted,drive
