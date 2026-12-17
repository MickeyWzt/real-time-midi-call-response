"""Spectral radiation of a moving string and its bow of contact.

A low-latency, mixed phase analysis/synthesis filter bank. Reference
recordings contribute stationary colour and temporal statistics only.
Pitch and phase of voiced motion always come from individual strings.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import fft,ndimage,signal
from scipy.special import expit
from . import filament as m
from .features import change_rate
from .strings import TUNING

RATE=24000
WIN=1200
STEP=120
FFT=1200
FRAME=STEP/RATE
W=np.hanning(WIN+1)[:-1].astype('f')**.78
SUM=float((W*W).sum())
EDGES=np.unique(np.rint(np.r_[0,2,3,np.arange(4,31),np.geomspace(31,601,65)]).astype('i'))
SIZE=len(EDGES)-1
FREQ=(EDGES[:-1]+EDGES[1:]-1)*.5*RATE/FFT
TILT=np.clip(np.log2((FREQ+70.)/1020.),-3,3).astype('f')
REGIONS=np.searchsorted(EDGES[:-1],np.arange(FFT//2+1),'right')-1
COUNTS=np.diff(EDGES).astype('f')
SHAPE=(1,2,4,8,15,26)
MODEL='radiation_1'
ANCHORS=np.array([0.,90.,290.,620.,1020.,1790.,3070.,5510.,8550.,11950.])
DB=np.float32(np.log(10.)/20.)
R0=-99.
def power_db(power):return np.log(np.maximum(power,1.e-11))*(.5/DB)
def amp(db):return np.exp(np.float32(DB)*db)

def analysis(x):
    a=np.lib.stride_tricks.sliding_window_view(np.pad(x,(WIN//2,WIN//2)),WIN)[::STEP]
    return fft.rfft(a*W,FFT)

def bands(spec):
    return np.add.reduceat(spec.real*spec.real+spec.imag*spec.imag,EDGES[:-1],axis=-1)*(2./(FFT*SUM))

def synthesis(y,length):
    a=fft.irfft(y,n=FFT,axis=-1)[:,:WIN]*W
    u=np.zeros(len(a)*STEP+WIN,'f')
    v=np.zeros_like(u)
    for i in range(WIN//STEP):
        p=a[i::WIN//STEP].reshape(-1)
        j=i*STEP
        u[j:j+len(p)]+=p
        v[j:j+len(p)].reshape(-1,WIN)[:]+=W*W
    return (u/v.clip(.05))[WIN//2:WIN//2+length]

def stats(P):
    # A reference follows register and touch without supplying the next
    # string motion. It does not retain an individual frame.
    energy=power_db(P.sum(-1))
    active=energy>np.max(energy)-32.
    if active.sum()<10:active=energy>energy.min()-1.
    colour=power_db(P[active])-energy[active,None]
    spectral=ndimage.gaussian_filter1d(np.percentile(colour,[42,84],axis=0),1.74,axis=1)
    activity=energy[active]
    time=np.abs(energy[4:]-energy[:-4])
    dynamic=np.percentile(activity,[4,28,69,96])-np.percentile(activity,89.)
    motion=np.percentile(time,[35,87,98]) if len(time) else np.zeros(3)
    return np.r_[spectral.flatten(),dynamic,motion].astype('f')

def windows(x):
    # 10 ms windows distinguish a nail or plectrum striking the wire
    # from the resonating string within the same low-frequency window.
    n=240
    y=np.lib.stride_tricks.sliding_window_view(np.pad(x,n//2),n)[::STEP]
    w=np.hanning(n).astype('f')
    z=fft.rfft(y*w)
    p=(z.real**2+z.imag**2)*(2./(n*(w*w).sum()))
    return np.add.reduceat(p,np.rint(ANCHORS[:-1]*.01).astype('i'),axis=1)

def sound(mov,count):
    order=np.argsort(mov[:,0])
    row=mov[order]
    time=(np.arange(count)*FRAME)[:,None]
    facts=[]
    fundamental=np.zeros((count,FFT//2+1),'f')
    for s,t in enumerate(TUNING):
        ix=np.flatnonzero(row[:,2]==s)
        if len(ix):
            notes=row[ix]
            at=np.searchsorted(notes[:,0],time[:,0]+.002)-1
            playing=at>=0
            pre=np.maximum(at-1,0)
            post=np.minimum(at+1,len(notes)-1)
            start,stop,u,pitch,gain,blade,num,direction=notes[np.maximum(at,0)].T
            wait=np.where(at<len(notes)-1,notes[post,0]-time[:,0],2.)
            age=time[:,0]-start
            dt=stop-time[:,0]
            rc=np.maximum(.0,-dt)
            touch=(pitch-notes[pre,3])
            angle=np.where(direction<-.02,.0,2.*direction-1.)
            amplitude=power_db(np.maximum(.001,gain)**2)
            aux=np.column_stack([(pitch-t)*.1,np.sin((pitch-t)*.81),
                amplitude/11.,blade-1.,angle,
                np.exp(-abs(age)/.009),np.exp(-abs(age)/.032),
                np.exp(-abs(age)/.16),np.exp(-abs(age)/.56),
                np.exp(-abs(dt)/.037),np.exp(-abs(dt)/.012),np.tanh(dt/.029),
                rc.clip(0,.35)*5.,np.log(((stop-start).clip(.02))/ .2),
                np.tanh((start-notes[pre,1])/.077),touch/6.,
                np.exp(-abs(wait)/.071),np.exp(-abs(wait)/.021),np.exp(-abs(wait)/.009),
                np.exp(-abs(wait)/.052)*notes[post,4],np.exp(-abs(wait)/.12)*(notes[post,3]-pitch)*.16])
            aux[~playing,:16]=0.
            pulse=(gain*np.exp(-rc/.062)*playing)**2
            partial=m.partials(pitch,s)/(RATE/FFT)
            tone=(np.exp(-np.maximum(.0,age[:,None])*.37*m.MULT)*m.MULT**(-1.38))
            j=np.rint(partial).astype('i').clip(0,FFT//2)
            line=pulse[:,None]*tone*(partial<FFT//2)
            # Multiple strings can reinforce the same frequency.
            fundamental[np.arange(count)[:,None],j]+=line.astype('f')
            facts.append(aux)
        else:facts.append(np.zeros((count,21),'f'))
    pitches=ndimage.gaussian_filter1d(fundamental,1.03,axis=1)
    guide=power_db(np.add.reduceat(pitches,EDGES[:-1],axis=1)).clip(-55.,12.)
    return np.column_stack([*facts,guide/19.]).astype('f')

def prepare(dry,mov,reference=None):
    if dry.ndim!=1:raise ValueError('Supply a mono sum of six generated strings')
    wave=analysis(dry)
    ps=bands(wave)
    drive=power_db(ps).clip(R0,21.)
    head=power_db(windows(dry)).clip(R0,21.)
    total=power_db(ps.sum(1)).clip(R0,21.)
    aux=sound(mov,len(ps))
    x=np.column_stack([drive/21.,head/18.,total/14.,aux]).astype('f')
    timbre=None if reference is None else stats(bands(analysis(reference)))
    return x,timbre,wave

def goal(y):
    p=bands(analysis(y))
    gain=np.percentile(p.sum(-1),93).clip(1.e-9)
    fine=windows(y)
    return (power_db(p/gain).clip(R0,21.),power_db(fine/gain).clip(R0,21.),
            power_db(p.sum(1)/gain).clip(R0,21.))

def wet_bins(db):
    """Piecewise-linear interpolation in log amplitude."""
    u=np.interp(np.arange(FFT//2+1)*RATE/FFT,FREQ,np.arange(SIZE))
    i=np.floor(u).astype('i').clip(0,SIZE-2)
    t=(u-i).astype('f')
    return db[:,i]*(1.-t)+t*db[:,i+1]

def radiate(wave,length,db,head,*,amount=1.,seed=91,fill=.0,loops=0,fine=.0):
    # Preserve exact phase for a driven mode. Newly excited sound in
    # a spectral valley uses a continuously windowed excitation.
    rng=np.random.default_rng(seed)
    initial=power_db(bands(wave)).clip(R0,28.)
    goal=initial*(1.-amount)+db*amount
    damp=np.clip((goal-(initial+19.))*.097,.0,1.)
    pressure=wave
    if fill:
        noise=analysis(rng.standard_normal(length,dtype='f'))
        noise*=amp((db-power_db(bands(noise))).clip(-116.,26.))[:,REGIONS]
        w=np.clip((FREQ+410.)/1400.,.46,1.).astype('f')
        pressure=pressure+noise*((.002+.36*damp)*fill*w)[:,REGIONS]
    for i in range(loops+1):
        gain=goal-power_db(bands(pressure))
        gain=ndimage.gaussian_filter1d(gain,[.82,.45][int(i>0)],axis=0)
        exact=gain[:,REGIONS]
        if i==0:
            smooth=wet_bins(gain)
            a=smooth*.39+exact*.61
        else:a=exact
        pressure=pressure*amp(a.clip(-31.,33.)*(1. if i==0 else .64))
        x=synthesis(pressure,length)
        if i<loops:pressure=analysis(x)
    if fine:
        # Link the 50 ms body estimate to the action at the nail.
        short=power_db(windows(x).sum(1))
        wanted=power_db((amp(head)**2).sum(1))
        amount=ndimage.gaussian_filter1d((wanted-short).clip(-12.,10.),.59)
        x*=amp(np.interp(np.arange(length),np.arange(len(amount))*STEP,amount)*fine)
    return x

@lru_cache(3)
def model(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)

def predict(x,c,w):
    def fn(h,k):return h@w[k+'W']+w[k+'B']
    def act(h):return h*expit(h)
    x=((x-w['avg'])/w['sd']).clip(-4.,4.)
    h=fn(x,'front')+fn(((c-w['center'])/w['scale']).clip(-3.,3.),'color')
    for j,d in enumerate(SHAPE):
        name=f'b{j}'
        v=act(fn(h,name+'p'))
        k=w[name+'k']
        a=np.pad(v,((2*d,2*d),(0,0)),mode='edge')
        y=a[:-4*d]*k[0]+a[d:-3*d]*k[1]+v*k[2]+a[3*d:-d]*k[3]+a[4*d:]*k[4]
        h=h+fn(act(y),name+'o')
    return w['base']+12.*(fn(act(h),'end')+x[:,:SIZE+10].clip(-2.75,3.)*w['dry'])
