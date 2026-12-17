"""Phase-preserving, gesture-conditioned rendering of steel strings.

Real pluck phases are left intact. A temporal model hears the six
excitations and predicts a slowly varying gain on each string / band.
The spectral prediction of the independent harmonic generator can
inform those gains without being heard as a second oscillator.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import fft,ndimage
from scipy.special import expit
from . import filament as f
from .features import change_rate
from .instrument import SR
from .stringsound import measured_style

MODEL='body_1'
RATE=24000
N=960
STEP=N//4
DILATION=(1,3,8,17)
# At low frequencies resolve neighbouring strings. In the upper
# register transfer spectral colour over several adjacent harmonics.
CENTER=np.r_[np.arange(50.,421.,37.),np.geomspace(465.,11400.,40)].astype('f')
B=len(CENTER)
BIN=np.rint(CENTER/(RATE/N)).astype('i')
BOUNDARIES=np.r_[0,(BIN[1:]+BIN[:-1]+1)//2]
FREQ=np.arange(N//2+1,dtype='f')*RATE/N
SIZE=FREQ.size
GROUP=np.searchsorted(BOUNDARIES,FREQ/(RATE/N),'right')-1
BANDS=tuple(int(v) for v in BOUNDARIES)
GAIN=np.float32(np.log(10.)/20.)
def from_db(x):return np.exp(x*GAIN)
def to_db(x):return np.log(x.clip(1.e-6))/GAIN

@lru_cache(4)
def window(n):
    # sqrt of the raised cosine. Both analysis and synthesis have
    # one such window; the total overlap is exactly two.
    return np.sin(np.arange(n,dtype='f')*(np.pi/n))

def transform(tracks,rate):
    data=tracks.astype('f',copy=False)
    n=round(N*rate/RATE);h=n//4
    w=window(n)
    padded=np.pad(data,((n//2,n//2),(0,0)))
    view=np.lib.stride_tricks.sliding_window_view(padded,n,axis=0)[::h]
    return fft.rfft(view*w,axis=-1)

def summarize(spec,n=N):
    return np.add.reduceat((spec.real**2+spec.imag**2)[...,:SIZE],BOUNDARIES,axis=-1)*(4./(n*n))

def inverse(spec,length,rate):
    n=round(N*rate/RATE);h=n//4
    y=fft.irfft(spec,axis=-1)*(window(n)*.5)
    out=np.zeros((h*(len(spec)+4),spec.shape[1]),'f')
    denominator=np.zeros(len(out),'f')
    weights=window(n)**2*.5
    for j in range(4):
        a=y[j::4].transpose(0,2,1).reshape(-1,out.shape[1])
        out[h*j:h*j+len(a)]+=a
        denominator[h*j:h*j+len(a)].reshape(-1,n)[:]+=weights
    keep=slice(n//2,n//2+length)
    return out[keep]/denominator[keep,None].clip(.000001)

def moves_to_guide(moves):
    n=int(moves[:,6].max())+1
    count=np.bincount(moves[:,6].astype('i'),minlength=n)
    size=count[moves[:,6].astype('i')]
    level=f.db(moves[:,4].clip(.004,3.))
    direction=np.where(moves[:,7]<-.1,0.,moves[:,7]*2.-1.)
    return np.column_stack([moves[:,:4],level,
          (.039+.014*moves[:,5]+.007*moves[:,2]).clip(.033,.145),direction,size,
          np.zeros(len(moves))]).astype('f')

def bands_at(pitch,amplitude):
    # Map a nonuniform array of overtones to physical frequency bands.
    hz=f.partials(pitch,np.arange(6))
    flat=np.searchsorted(BOUNDARIES,hz/(RATE/N),'right')-1
    row=np.arange(pitch.size).reshape(*pitch.shape,1)
    index=row*B+flat
    amp=amplitude*amplitude*(hz<11430.)
    return np.bincount(index.ravel(),amp.ravel(),minlength=pitch.size*B).reshape(
                            *pitch.shape,B).astype('f')

def descriptors(power,moves,style,harmonic=True):
    rows=moves_to_guide(moves)
    length=len(power)
    v,key,hold,idx=f.guide(rows,length*2)
    address=f.geometry(v[::2],key[::2])
    drive=(10.*np.log10(power.clip(1.e-10))).clip(-93.,18.)
    total=10.*np.log10(power.sum(-1,keepdims=True).clip(1.e-10))
    shared=10.*np.log10(power.sum(1,keepdims=True).clip(1.e-10))
    shared=np.broadcast_to(shared,drive.shape)
    x=np.concatenate((address,drive/19.,total/14.,shared/19.),axis=-1)
    if harmonic:
        # The existing harmonic instrument supplies the intended
        # timbre, never an additive waveform or an aligned target.
        tone,air,bend=f.prediction(f.geometry(v,key),style)
        tone,bend=tone[::2],bend[::2]
        p=bands_at(key[::2],f.undb(tone)*hold[::2,...,None])
        aux=(10.*np.log10((p+.000000003).clip(1.e-10))).clip(-87.,6.)
        x=np.concatenate((x,aux/19.,bend[...,None]),-1)
    return x.astype('f')

@lru_cache(3)
def load(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz')) as archive:
        return dict(archive)

def curve(x,style,w=None):
    if w is None:w=load()
    def lin(h,k):return h@w[k+'W']+w[k+'B']
    def act(a):return a*expit(a)
    z=((x[...,:len(w['avg'])]-w['avg'])/w['sd']).clip(-4.,4.)
    z=lin(z,'signal')+lin(((style-w['style'])/w['contrast']).clip(-3.,3.),'color')
    for j,d in enumerate(DILATION):
        name='u'+str(j)
        a=act(lin(z,name+'left'))
        b=np.pad(a,((d,d),(0,0),(0,0)),mode='edge')
        tap=b[:-2*d]*w[name+'kernel'][0]+a*w[name+'kernel'][1]+b[2*d:]*w[name+'kernel'][2]
        h=act(tap+lin(a.mean(1,keepdims=True),name+'bus'))
        z=z+lin(h,name+'out')
    out=lin(act(z),'head')
    return -4.+19.*np.tanh(out[...,:B]*.52)+6.*np.tanh(out[...,B:])

@lru_cache(3)
def blend_bins(size):
    loc=np.interp(np.arange(size)*RATE/N,CENTER,np.arange(B))
    j=np.floor(loc).astype('i').clip(0,B-2)
    return j,(loc-j).astype('f')

def color(spec,gain,n,rate,amount=1.):
    i,a=blend_bins(spec.shape[-1])
    gain=ndimage.gaussian_filter1d(gain,.64,axis=0,mode='nearest')
    gain=ndimage.gaussian_filter1d(gain,.48,axis=-1,mode='nearest')
    step=len(gain)
    for j in range(0,step,144):
        s=slice(j,j+144)
        value=gain[s,...,i]*(1.-a)+gain[s,...,i+1]*a
        spec[s]*=from_db(value*np.float32(amount))
    return inverse(spec,n,rate)

def process(tracks,rate,moves,style,amount=1.,w=None,stats=None):
    if w is None:w=load()
    spec=transform(tracks,rate)
    power=summarize(spec,round(rate*N/RATE))
    x=descriptors(power,moves,np.asarray(style,'f'),len(w['avg'])>159)
    y=curve(x,np.asarray(style,'f'),w)
    if stats is not None:
        select=power>.00001
        stats.update(model=MODEL,frames=len(spec),average=float(y[select].mean()) if select.any() else .0)
    return color(spec,y,len(tracks),rate,amount)
