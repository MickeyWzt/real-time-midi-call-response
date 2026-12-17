"""Conditional functional model of left-hand travel and cyclic expression.

A cycle's intensity, pressure, pitch and colour share latent coordinates.
The target fret stays under musical control. No ground-truth audio, MIDI
phrase or individual trajectory is loaded by this model.
"""
from __future__ import annotations
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from .instrument import ROOT
from .strings import TUNING

SIZE=41
KNOTS=np.linspace(0.,1.,SIZE)
MODEL='motion_1'
MODES=('slide','bend','vibrato','slow','trill','tremolo')

def conditions(mode,s,p,delta):
    fret=p-TUNING[s]
    directed=mode in ('slide','bend')
    distance=np.clip(abs(delta)-1.,0.,9.) if directed else 0.
    sign=np.sign(delta) if directed else 0.
    octave=np.clip((p-62.)/14.,-1.5,1.5)
    wire=(s-2.5)/2.5
    return np.asarray([1.,wire,octave,(fret-9.)/11.,sign,sign*wire,
        min(distance,1.),np.log1p(distance),sign*min(distance,1.),distance*.25,
        float(s<3),max(octave,0.),float(fret<4),sign*octave],float)

@lru_cache(2)
def weights(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:return dict(z)

def generate(mode,x,rng,w,variation=.72):
    poly=w[mode+'_fit']
    mu=x@poly
    if variation>0.:
        f=w[mode+'_basis']
        z=rng.normal(size=x.shape[:-1]+(len(f),))
        mu+=variation*(np.clip(z,-2.2,2.2)@f)
    # Set a conservative bound on the four timescales and dynamic range.
    return np.clip(mu,w[mode+'_low'],w[mode+'_high'])

@dataclass(frozen=True)
class Shape:
    travel:float
    index:float
    width:float
    irregular:float
    asymmetry:float
    pitch:np.ndarray
    level:np.ndarray
    color:np.ndarray

def shape(mode,s,p,delta,rng):
    x=conditions(mode,s,p,delta)
    a=generate(mode,x,rng,weights())
    freq,gain,bright=a[5:].reshape(3,SIZE)
    return Shape(float(a[0]),float(a[1]),float(a[2]),float(a[3]),float(a[4]),freq,gain,bright)

def motion(mode,s,p,duration,rng,delta=0.,depth=None,period=None):
    a=shape(mode,s,p,delta,rng)
    # 8 ms knots can represent a fast vibrato while leaving control-rate
    # interpolation at the sound engine independent of the device block.
    t=np.linspace(0.,duration,max(18,int(np.ceil(duration/.008))+1))
    if mode in ('slide','bend'):
        if mode=='bend':
            width=np.clip(a.width*.97,.061,.52*duration)
            begin=np.clip(a.index*duration,.022,.36*duration)
            q=np.clip((t-begin)/width,0.,1.)
        else:
            width=np.clip(a.width,.052,.67*duration)
            begin=.0
            q=np.clip(t/width,0.,1.)
        contour=a.pitch.copy()
        rise=contour-np.linspace(contour[0],contour[-1]-1, SIZE)
        # The arrival must settle close to the real destination. Maintain
        # the measured inflection through the centre of the transition.
        travel=np.interp(q,KNOTS,np.clip(rise,-.053,1.055))
        after=np.maximum(0.,t-begin-width)
        release=rng.uniform(-.044,.046)*np.sin(np.pi*np.minimum(after/.17,1.))
        pitch=travel*delta+release
        if mode=='slide' or delta<0:pitch-=delta
        amplitude=np.interp(q,KNOTS,a.level)
        tilt=np.interp(q,KNOTS,a.color)
        fade=np.minimum(1.,q*7.)*np.exp(-after/.13)
        tilt=tilt*fade
        amplitude=amplitude*fade
    elif mode in ('slow','vibrato'):
        width=a.width
        if period is not None:width=.62*period+.38*width
        width=float(np.clip(width,.135,1.28))
        start=min(a.index*.55,duration*.34,.28)
        # Begin below the first peak, accelerate or ease through the
        # release as measured. Irregularity changes once per cycle.
        count=int(np.ceil(duration/width))+3
        increments=np.maximum(.64,1.+rng.normal(0.,min(.12,a.irregular),count))
        grid=np.r_[0.,np.cumsum(increments*width)]
        phase=np.interp(np.maximum(t-start,0.),grid,np.arange(len(grid)))
        q=(phase+a.asymmetry)%1.
        fade=np.sin(.5*np.pi*np.clip((t-start)/max(.073,width*.88),0.,1.))**1.2
        fade*=np.interp(phase,np.arange(count),np.clip(rng.normal(1,.096,count),.7,1.31))
        depth=float(np.clip(a.travel*.34 if depth is None else depth,.067,.74))
        def loop(z):
            v=np.array(z)
            v-=np.linspace(0.,v[-1]-v[0],SIZE)
            return np.interp(q,KNOTS,v)*fade
        pitch=loop(a.pitch)*depth
        amplitude=loop(a.level)
        tilt=loop(a.color)
    else:raise ValueError(mode)
    path=tuple((float(x),float(y)) for x,y in zip(t,pitch))
    shape_path=tuple((float(x),float(np.clip(y*.74,-7.,4.)),float(np.clip(z*.53,-6.,5.)))
                     for x,y,z in zip(t,amplitude,tilt))
    return ((int(s),path),),((int(s),shape_path),)
