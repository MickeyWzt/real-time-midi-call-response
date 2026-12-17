"""Bounded level, spectral envelope and harmonic concentration control.

The estimator describes the player's sound across attacks, sustained notes and
releases. Apply only real-valued gain to the newly excited strings. Preserve
stereo phase, and overlap-add the correction, leaving the dry signal intact
for an identity transform. Nothing runs on the audio callback thread.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import ndimage,fft
from . import voiced as m
from .features import mono

BIN=int(m.BINS[-1])
DB=np.float32(np.log(10.)/20.)

@lru_cache(2)
def basis():
    f=np.log(np.maximum(1.,np.arange(BIN)*m.RATE/m.N))
    z=np.log(m.HZ)
    eye=np.eye(m.B)
    return np.array([np.interp(f,z,v) for v in eye],'f')

def analyze(y,sr,points,style,family,w=None):
    if sr not in (m.RATE,2*m.RATE):raise ValueError('Unsupported internal sample rate')
    f=sr//m.RATE
    z=m.waves(mono(y),f*m.N,f*m.H)
    p=m.power(z)
    obs=m.descriptors(p)
    x=m.features(obs,points,style,family)
    control=m.predict(x,m.weights() if w is None else w)
    return z,p,obs,control

def gains(p,obs,control,amount=1.,mix=(.78,.92,.70)):
    # No abrupt level compensation in the noise floor or at a hard mute.
    trust=np.clip((obs[:,:1]+46.)/27.,0.,1.)*np.float32(amount)
    level,color,grain=np.split(control,[1,m.B+1],axis=1)
    level=ndimage.gaussian_filter1d(level,1.45,axis=0,mode='nearest')
    color=ndimage.gaussian_filter1d(color,2.12,axis=0,mode='nearest')
    level=4.8*np.tanh(level*(mix[0]/4.8))
    color=8.*np.tanh(color*(mix[1]/8.))
    curve=color@basis()
    if mix[2]:
        # Within each wide band redistribute some energy between exposed
        # partials and quiet neighbouring bins. Preserve their relative order.
        grain=ndimage.gaussian_filter1d(grain,2.75,axis=0,mode='nearest')
        a=p[:,:BIN]
        lo=m.SHAPES[0]
        avg=np.add.reduceat(a,m.SHAPES[:-1],axis=1)/m.WIDTHS.astype('f')
        tilt=m.db(a[:,lo:])-np.repeat(m.db(avg),m.WIDTHS,axis=1)
        strength=np.clip(grain*(mix[2]*.145),-.16,.19)
        curve[:,lo:]-=tilt.clip(-19.,16.)*np.repeat(strength,m.WIDTHS,axis=1)
    curve*=trust
    # Remove the global level change induced by timbre alone.
    ratio=np.exp(curve*DB)
    s=p[:,:BIN]
    normal=np.sqrt((s.sum(1,keepdims=True)+1.e-10)/((s*ratio*ratio).sum(1,keepdims=True)+1.e-10))
    ratio*=normal
    ratio*=np.exp(level*trust*DB)
    ratio[:,:2]=1.
    ratio[:,-22:]+=(1.-ratio[:,-22:])*np.linspace(0.,1.,22,dtype='f')
    return ratio.clip(.28,3.75)

def add_delta(y,z,ratio,hop):
    n=2*(z.shape[-1]-1)
    win=m.window(n)
    correction=np.zeros_like(z)
    correction[:,:ratio.shape[1]]=z[:,:ratio.shape[1]]*(ratio-1.)
    shaped=fft.irfft(correction,axis=1,overwrite_x=True)
    shaped*=win
    out=np.zeros(len(y)+n,'f')
    weight=np.zeros_like(out)
    sq=win*win
    # The number of partially overlapping frames is small and independent
    # of the recording length. Strides within each group do not overlap.
    step=(n+hop-1)//hop
    for i in range(min(step,len(z))):
        block=shaped[i::step]
        def frames(target):
            view=np.lib.stride_tricks.sliding_window_view(target[i*hop:],n,writeable=True)
            return view[::hop*step][:len(block)]
        frames(out)[:]+=block
        frames(weight)[:]+=sq
    region=slice(n//2,n//2+len(y))
    return y+out[region]/np.maximum(weight[region],1.e-5)

def render(y,sr,info,amount=1.,mix=(.78,.92,.70)):
    z,p,obs,control=info
    ratio=gains(p,obs,control,amount,mix)
    hop=m.H*(sr//m.RATE)
    if y.ndim==1:return add_delta(y,z,ratio,hop)
    return np.stack([add_delta(v,m.waves(v,2*(z.shape[1]-1),hop),ratio,hop) for v in y.T],axis=1)

def perform(y,sr,notes,profile):
    stamp=profile.voice
    if (not notes or not stamp.values or len(y)<sr//15 or profile.drive>.50
        or profile.selection not in ('auto','locked',profile.family)):return y
    points=m.events(notes)
    info=analyze(y,sr,points,np.asarray(stamp.values,'f'),profile.family)
    power=(.62+.38*min(1.,stamp.count/7.))*(1.-.92*profile.drive)
    hand=getattr(profile,'fingernail',None)
    if profile.family=='nylon' and hand and hand.mean:
        from . import nail
        extra=nail.control(info[2],points,np.asarray(stamp.values,'f'),
                  (np.asarray(hand.mean,'f'),np.asarray(hand.support,'f')))
        # Keep the multi-instrument control as a prior on short references.
        trust=float(np.clip((stamp.count-2.)/6.,.0,1.))
        revised=info[3]+trust*(extra-info[3])
        mix=(.78+.19*trust,.92+.19*trust,.70+.10*trust)
        return render(y,sr,(*info[:3],revised),power,mix)
    return render(y,sr,info,power)
