"""Transfer the reference's transient contrast and spatial depth.

Only distributions of envelope motion cross the phrase boundary. A
decorrelated pair of measured reflection fields receives the new performance.
The direct wave keeps the timing, tuning, fret noise and phase of each string.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import ndimage,signal
from scipy.special import expit
from . import perspective,voiced
from .features import change_rate,mono

MODEL='ambience_1'
RATE=24000
N=576
H=144
EDGES=np.array([50.,150.,245.,385.,590.,970.,1600.,3000.,5700.,11150.])
CENTERS=np.sqrt(EDGES[1:]*EDGES[:-1])
CUT=np.rint(EDGES*N/RATE).astype(int)
B=len(CENTERS)
FEATURES=6
FAMILIES=('electric','steel','nylon')
TIME=np.float32(H/RATE)
BOUND=np.array([3.8,5.6,5.1,3.8,3.6,3.2],'f')
WET=np.array([.87,1.16],'f')
LIMIT=np.float32(np.log(10.)/20.)

@dataclass(frozen=True)
class Capture:
    values:tuple=()
    duration:float=0.

def bands(z):
    return np.add.reduceat(z,CUT,axis=-1)[...,:B]

def energy(z):
    return bands(z.real**2+z.imag**2)

def magnitude(x):
    return energy(voiced.waves(x,N,H))

def contour(p):
    # Power in dB relative to one robust broadband reference level.
    full=voiced.db(p.sum(1))
    peak=max(-112.,float(np.percentile(full,90)))
    lev=(full-peak).clip(-74.,16.)
    band=(voiced.db(p)-peak).clip(-84.,16.)
    return np.column_stack((lev,band)).astype('f')

def statistics(levels):
    # Separate dynamic range from the rate of level variation. A soft,
    # close-miked stroke and a distant loud one can have the same RMS.
    alive=levels[:,0]>-29.
    if alive.sum()<12:alive=levels[:,0]>-55.
    if alive.sum()<6:alive[:]=True
    base=np.percentile(levels[alive],84,axis=0)
    local=(levels-base).clip(-38.,12.)
    values=[base,*np.percentile(local[alive],[5,27,53,96],axis=0)]
    for lag in (1,4,14,41):
        if len(levels)<=lag+1:
            values.extend([np.zeros(B+1)]*3)
            continue
        use=alive[lag:]|alive[:-lag]
        delta=(local[lag:]-local[:-lag])[use].clip(-22.,22.)
        if not len(delta):delta=np.zeros((1,B+1))
        values.extend([np.mean(abs(delta),0),np.mean(np.maximum(delta,0.)**2,0)**.5,
                      np.mean(np.minimum(delta,0.)**2,0)**.5])
    last=local
    for k in (1.3,5.,17.,43.):
        low=ndimage.gaussian_filter1d(local,k,axis=0,mode='nearest')
        motion=(last-low)[alive]
        values.append(np.mean(motion**2,axis=0)**.5)
        last=low
    return np.array(values,'f').ravel()

def capture(y,sr):
    if len(y)<.62*sr:return Capture()
    x=change_rate(mono(y[-sr*12:]),sr,RATE)
    v=statistics(contour(magnitude(x)))
    return Capture(tuple(map(float,v)),round(len(x)/RATE,5))

def describe(raw,style,family):
    # Both excerpts may contain completely different notes. These
    # statistics do not preserve a sequence of pitches, chords or onsets.
    return np.r_[raw,style,style-raw,[family==f for f in FAMILIES]].astype('f')

def controls(levels,events):
    # Nonlinear basis of time-varying level, dynamics, pick and release
    # responses. Shapes are continuous through the recorded note-offs.
    length=len(levels)
    t=np.arange(length,dtype='f')*TIME
    ix=(np.searchsorted(events[:,0],t+.009,side='right')-1).clip(0,len(events)-1)
    age=t-events[ix,0]
    off=age-events[ix,1]
    h=levels[:,0]
    a=levels[:,1:]
    delta=h-ndimage.gaussian_filter1d(h,13,mode='nearest')
    play=h>-28.
    if play.sum()<7:play[:]=True
    center=np.percentile(a[play],72,axis=0).astype('f')
    peak=np.percentile(h[play],70)
    q=lambda v:np.broadcast_to(v.reshape(-1,1),a.shape)
    onset=np.exp(-.5*((age-.018)/.028)**2)
    after=expit((off+.009)*80.)*np.exp(-np.maximum(.0,off)/.174)
    transient=np.clip(delta/8.,-1.,1.)
    dynamics=np.clip((h-peak)/15.,-1.2,.7)
    color=np.clip((a-center[None,:]-.57*(h-peak)[:,None])/15.,-1.,1.)
    out=np.stack([np.ones_like(a),q(dynamics),color,q(onset),q(after),q(transient)],axis=-1).astype('f')
    return ndimage.gaussian_filter1d(out,1.35,axis=0,mode='nearest')

@lru_cache(8)
def reflections(sr,side):
    # Distinct paths for early reflections and diffuse late energy.
    # No first-arrival component or leading delay in the direct path.
    if sr not in (RATE,RATE*2):raise ValueError('unsupported room rate')
    bank=perspective.rooms()
    out=[]
    for i in range(2):
        y=change_rate(bank[i,side],48000,sr).copy()
        t=np.arange(len(y))/sr
        if i==0:
            y*=np.clip((.049-t)/.018,.0,1.)
            y=y[:round(.050*sr)]
        else:
            y*=np.clip((t-.027)/.018,.0,1.)
        y/=max(.0001,np.linalg.norm(y))
        out.append(y)
    return tuple(out)

def returns(x,sr,side=0):
    signals=[]
    level=np.linalg.norm(x)
    for ir in reflections(sr,side):
        a=signal.oaconvolve(x,ir)[:len(x)]
        k=np.clip(level/max(.00001,np.linalg.norm(a)),.29,3.)
        signals.append(a*np.float32(k))
    return signals

def covariance(x):
    # At training time these six entries are sufficient to differentiate
    # the exact sub-band power of any linear blend including cross terms.
    z=[voiced.waves(v,N,H) for v in [x,*returns(x,RATE)]]
    entries=[energy(k) for k in z]
    for i,j in ((0,1),(0,2),(1,2)):
        entries.append(2.*bands(z[i].real*z[j].real+z[i].imag*z[j].imag))
    return np.stack(entries,-1)

# Inference
@lru_cache(2)
def weights(model=MODEL):
    from .instrument import ROOT
    with np.load(ROOT/'models'/(model+'.npz'),allow_pickle=False) as src:return dict(src)

def decode(x,state,normalised=False):
    a=x if normalised else np.clip((x-state['mean'])/state['std'],-4.,4.)
    for i in range(3):
        a=a@state['w'+str(i)].T+state['b'+str(i)]
        if i<2:a*=expit(a)
    return a

def parameters(x,state):
    y=decode(x,state).reshape(B,FEATURES+2)
    def nearby(v):
        return .7*v+.15*np.vstack((v[0],v[:-1]))+.15*np.vstack((v[1:],v[-1]))
    k=nearby(np.tanh(y[:,:-2]))*BOUND
    w=nearby(expit(y[:,-2:]-1.7))*WET
    return k,w

@lru_cache(1)
def interpolation():
    freq=np.arange(N//2+1,dtype='f')*(RATE/N)
    # Piecewise-linear in octaves and taper the last half octave. The
    # wide filters have no brick walls at band boundaries.
    x=np.log2(freq.clip(24.))
    basis=np.stack([np.interp(x,np.log2(CENTERS),row) for row in np.eye(B)])
    return (basis*np.clip((12000.-freq)/2900.,.0,1.)).astype('f')

def analysis(y,sr,events,style,family,state=None):
    scale=sr//RATE
    z=voiced.waves(mono(y),N*scale,H*scale)
    r=contour(energy(z))
    x=describe(statistics(r),style,family)
    d=controls(r,events)
    k,w=parameters(x,weights() if state is None else state)
    return z,d,k,w

def apply(y,sr,info,amount=1.,field=1.,steps=False):
    z,d,k,w=info
    if sr not in (RATE,2*RATE):raise ValueError('unsupported output rate')
    if not amount and not field:return y
    scale=sr//RATE;hop=H*scale
    n=N*scale
    hertz=interpolation()
    gain=(d*k[None,:,:]).sum(-1).clip(-9.,9.)*np.float32(amount)
    if steps:
        ratio=np.exp(LIMIT*gain)
        lerp=np.searchsorted(CUT[1:],np.arange(N//2+1),side='right').clip(0,B-1)
        ratio=ratio[:,lerp]
        wet=w.T[:,lerp]*np.float32(field)
    else:
        ratio=np.exp(LIMIT*(gain@hertz))
        wet=w.T@hertz*np.float32(field)
    b=ratio.shape[1]
    def process(x,side,direct):
        # Inject the convolved paths coherently, preserving the phase
        # relationship inside each channel. Frequencies above 12 kHz
        # retain their unmodified direct recording.
        change=np.zeros_like(direct)
        change[:,:b]=direct[:,:b]*(ratio-1.)
        if field:
            for response,shape in zip(returns(x,sr,side),wet):
                q=voiced.waves(response,n,hop)
                change[:,:b]+=q[:,:b]*shape*ratio
        return reconstruct(x,change,n,hop)
    if y.ndim==1:return process(y,0,z)
    return np.column_stack([process(x,i,voiced.waves(x,n,hop)) for i,x in enumerate(y.T)])

def reconstruct(x,change,n,hop):
    from scipy import fft
    curve=voiced.window(n)
    y=fft.irfft(change,axis=1,overwrite_x=True)*curve
    err=np.zeros(len(x)+n,'f')
    norm=np.zeros(len(x)+n,'f')
    step=n//hop
    assert step*hop==n
    for i in range(min(len(y),step)):
        a=y[i::step]
        r=slice(i*hop,i*hop+len(a)*n)
        err[r]+=a.ravel()
        norm[r].reshape(-1,n)[:]+=curve**2
    start=n//2;stop=start+len(x)
    return x+err[start:stop]/norm[start:stop].clip(.00001)

def perform(y,sr,notes,profile):
    style=profile.ambience
    if (style.duration<.62 or not style.values or not notes or profile.drive>.44
          or profile.selection not in ('auto','locked',profile.family)):return y,None
    z,d,k,w=info=analysis(y,sr,voiced.events(notes),np.array(style.values,'f'),profile.family)
    trust=float(min(1.,.26+style.duration*.31)*(1.-profile.drive))
    amount=.52*trust
    field=.62*trust
    result=apply(y,sr,info,amount,field)
    return result,dict(early=round(float(np.mean(w[:,0])*field),4),
                  diffuse=round(float(np.mean(w[:,1])*field),4),
                  contrast=round(float(np.mean(k[:,1])*amount),4))
