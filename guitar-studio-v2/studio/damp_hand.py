"""Apply the learned coordination of string releases to a new score."""
from dataclasses import replace
import numpy as np
from scipy.special import softmax
from .release_field import features,moments,predict,K,D,MODEL
from . import fret_pressure

def matrix(notes):
    n=len(notes)
    t,up,level,stem=np.zeros((4,n))
    pitch,offset,power,stop=np.zeros((4,n,6))
    for j,g in enumerate(notes):
        t[j]=g.t
        up[j]=0. if g.up is None else 1. if g.up else -1.
        level[j]=g.gain
        for k,(s,p) in enumerate(g.strings):
            pitch[j,s]=p
            power[j,s]=g.dynamics[k] if g.dynamics else 1.
            offset[j,s]=g.offsets[k] if g.offsets else .0
            stop[j,s]=g.string_hold[k] if g.string_hold else g.duration
        stem[j]=np.percentile(stop[j,pitch[j]>0],80.)
    return t,pitch,offset,up,level,stem,power,stop

def realize(x,power,pitch,rng,noise=.68):
    prior,mean,std=moments(predict(x))
    # Conditional on the gesture's distribution of bass / melody
    # pressure. Do not overwrite a quiet string with a loud latent hit.
    active=pitch>0
    amplitude=np.log(power.clip(.12,2.35))
    energy=mean[:,:,:,1]
    distance=(energy-amplitude[:,None])**2/(.48**2+std[:,:,:,1]**2)
    log=np.log(prior.clip(1.e-9))-.35*(distance*active[:,None]).sum(2)
    profile=softmax(log,axis=1)
    at=(np.cumsum(profile,1)<rng.random((len(x),1))).sum(1).clip(0,K-1)
    rows=np.arange(len(x))
    detail=rng.standard_normal((len(x),6,D)).clip(-2.15,2.15)
    # Only the small residual is independent. The predominant
    # pattern of damping comes from the shared state of the hand.
    return mean[rows,at]+noise*detail*std[rows,at]

def perform(notes,spec,seed,turn,thumb=False):
    if len(notes)<3 or not any(g.multi for g in notes):return notes
    t,pitch,offset,up,level,stem,power,stop=matrix(notes)
    x,wait=features(t,pitch,offset,up,level,stem)
    rng=np.random.default_rng([seed,turn,77468])
    field=realize(x,power,pitch,rng)
    extent,pressure=fret_pressure.decode(x,seed,turn)
    output=[]
    for j,(g,v) in enumerate(zip(notes,spec)):
        if not g.multi or g.pitch_paths or g.contacts or g.color_paths:
            output.append(g);continue
        s=np.array([u for u,q in g.strings])
        held=stop[j,s]
        tone=field[j,s]
        # At a cut between grips, fretted strings have to come off
        # before the hand moves. A continuing thumb is allowed across
        # an intervening brush on the higher strings of the same grip.
        change=j+1<len(notes) and spec[j+1].group!=v.group
        tap=v.following<v.duration-.034
        cap=wait[j,s].copy()
        if j+1<len(notes):
            if tap:cap=np.minimum(cap,v.following+.008)
            elif change:cap=np.minimum(cap,t[j+1]-t[j])
            elif not thumb:cap=np.minimum(cap,(t[j+1]-t[j])*1.07)
        predicted=stem[j]*np.exp(tone[:,0].clip(-1.56,.57))
        strength=.83 if j+1<len(notes) else .64
        lifted=np.exp((1.-strength)*np.log(held.clip(.04))+strength*np.log(predicted.clip(.04)))
        if thumb and v.place.voice!='high':
            lifted[0]=max(lifted[0],held[0]*.96)
        if g.fret_lift:lifted=np.minimum(lifted,held)
        # An interrupted attack must never re-open an already stopped
        # string. Legato is retained when supported by the hand.
        linked=(wait[j,s]-held<.013)&(lifted>=.918*held)&(v.place.connected>.44)
        lifted=np.where(linked,held,lifted)
        lifted=np.minimum(np.maximum(offset[j,s]+.046,lifted),np.minimum(cap,2.38))
        lifted=np.maximum(offset[j,s]+.007,lifted)
        drive=power[j,s].clip(.12,1.96)**.66*np.exp(.67*tone[:,1].clip(-1.98,.77))
        drive=(drive/np.sqrt(np.mean(drive**2))).clip(.14,2.04)
        floor=offset[j,s]+.044
        roof=np.minimum(cap,2.38)
        if g.fret_lift:roof=np.minimum(roof,held)
        if thumb and v.place.voice!='high':
            floor[0]=max(floor[0],.91*held[0])
        if j==len(notes)-1:roof=np.minimum(roof,held*1.06)
        floor=np.minimum(floor,roof)
        lifted,drive=fret_pressure.project(lifted,drive,floor,roof,tone,
             extent[j],pressure[j],thumb,v.place.voice!='high')
        color=[]
        for num,duration,bite in zip(s,lifted,tone[:,2]):
            # The bite of a pick is concentrated at the contact, not a
            # sustained high shelf over every pitch on that string.
            b=float(np.clip(6.1*bite,-5.1,5.4))
            color.append((int(num),((0.,0.,b),(.022,0.,.71*b),(.084,0.,.27*b),(.17,0.,.0))))
        output.append(replace(g,string_hold=tuple(map(float,lifted)),duration=float(lifted.max()),
                        dynamics=tuple(map(float,drive)),color_paths=tuple(color)))
    return output
