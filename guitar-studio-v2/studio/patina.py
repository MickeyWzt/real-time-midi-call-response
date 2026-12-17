"""Acoustic fingerprint of the player's attack, release and string travel.

All distributions are unordered and coarse in frequency. The renderer
never sees player audio or a sequence of source features.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage,signal
from .features import change_rate,mono
from . import radiation as m
from . import winding

EDGES=np.array([.0,170.,370.,590.,840.,1180.,1710.,2250.,3150.,4630.,7000.,10500.,12100.])
IDX=np.searchsorted(m.FREQ,EDGES[:-1]).clip(0,m.SIZE-1)
F=np.sqrt(EDGES[:-1]*EDGES[1:]).astype('f')
LEV=np.array([.68,1.25,2.3,3.4,4.9,7.6,8.5,9.1,9.2,9.1,8.6,7.2],'f')
Q=np.array([4.,11.,27.,50.,72.,87.,93.,97.,99.5])

@dataclass(frozen=True)
class Print:
    style:tuple=()
    colour:tuple=()
    span:tuple=()
    attack:tuple=()
    scale:float=.0
    count:int=0
    scrape:float=-40.
    rate:float=.0
    pitch:float=2360.
    dynamic:tuple=()

def tonal(p):
    # Relative sound pressure of adjacent string radiation bands. Keep
    # the overall amplitude as an independent dimension of the sound.
    db=m.power_db(p.sum(1))
    col=m.power_db(np.add.reduceat(p,IDX,axis=1))-db[:,None]
    base=np.percentile(db,93.)
    use=db>base-26.
    rise=db-np.roll(db,5)
    rise[:5]=0.
    strength=p[:,m.FREQ>=1450.].sum(-1)
    centroid=m.power_db(strength)-db
    return db,col,use,rise,centroid

def summarize(p):
    db,col,use,rise,centroid=tonal(p)
    if use.sum()<24:return (),(),(),0.
    active=col[use]
    # Estimate typical attack and decay differences at comparable
    # loudness. Attacks can have different edge and body in a stroke.
    a=use&(rise>2.5)
    r=use&(rise<-.9)
    mean=np.median(active,axis=0)
    head=np.median(col[a],axis=0)-mean if a.sum()>10 else mean*0.
    tail=np.median(col[r],axis=0)-mean if r.sum()>10 else mean*0.
    q=np.percentile(active,Q,axis=0)
    return (tuple(tuple(map(float,b)) for b in q),
        tuple(map(float,np.percentile(centroid[use],Q))),
        (tuple(map(float,head)),tuple(map(float,tail))),min(1.,float(use.sum())/610.))

def detect(a):
    y=m.windows(a)
    db=m.power_db(y.sum(-1))
    high=m.power_db(y[:,5:].sum(1))
    hot=np.percentile(db,93.)
    # A fret slide is a short moving ridge above the pitched bed. A
    # loud chord or a uniformly bright instrument is poor evidence.
    level=high-db
    h=ndimage.gaussian_filter1d(high,1.)
    peaks=signal.find_peaks(h,distance=39,prominence=6.)[0]
    keep=[]
    for i in peaks:
        if h[i]<hot-26. or level[i]<-7.6:continue
        gap=np.median(level[max(0,i-21):i+22])
        if level[i]<gap+4.3:continue
        if high[i]<np.median(high[max(0,i-36):i+37])+8.:continue
        # Count as a candidate only if at least one winding mode
        # stands clear of the high-frequency noise bed.
        j=i*m.STEP
        v=a[max(0,j-238):j+238]
        p=np.abs(np.fft.rfft(v*np.hanning(len(v)),1200))**2
        region=p[74:294]
        band=region.max()/max(1.e-12,np.mean(region))
        if band<6.5:continue
        pick=int(np.argmax(region[:121])+74)
        if p[pick]<.025*region.max():continue
        keep.append((high[i]-hot,pick*20.))
    if not keep:return 0,-40.,0.,2360.
    gain,freq=np.array(keep).T
    return len(keep),float(np.median(gain)),len(keep)*m.RATE/max(1,len(a)),float(np.median(freq))

def capture(x,sr):
    a=change_rate(mono(x[-14*sr:]),sr,m.RATE)
    if len(a)<.42*m.RATE:return Print()
    p=m.bands(m.analysis(a))
    mark=summarize(p)
    return Print(tuple(map(float,m.stats(p))),*mark,*detect(a),character(a))

def character(a):
    db=m.power_db(m.windows(a).sum(1))
    stop=np.percentile(db,93)-34.
    if (db>stop).sum()<39:return ()
    high=db[4:]-db[:-4]
    use=np.maximum(db[4:],db[:-4])>stop
    if use.sum()<19:return ()
    return tuple(map(float,np.percentile(high[use],[3,13,26,74,87,97])))

def pluck(y,source,amount=.86):
    if not source.dynamic or not amount:return y
    dest=character(y)
    if not dest:return y
    delta=np.asarray(source.dynamic)-dest
    db=m.power_db(m.windows(y).sum(1))
    motion=db[4:]-db[:-4]
    # Compute the minimum-energy, regularized pressure correction
    # consistent with the measured distribution of local slopes.
    score=np.interp(motion,dest,delta)
    slope=ndimage.gaussian_filter1d(score,.83)
    power=np.percentile(db,93.)
    protect=((np.maximum(db[4:],db[:-4])-power+39.)/14.).clip(.0,1.)
    b=slope*protect
    raw=np.pad(b,(4,0))-np.pad(b,(0,4))
    # D'D has offsets +/-4. Short symmetric FIR expansion of the
    # regularized inverse. No forced pulse or time shift.
    shift=raw*.423
    base=shift
    for _ in range(7):
        shift=base+.423*(np.pad(shift[:-4],(4,0))+np.pad(shift[4:],(0,4)))
    shift=ndimage.gaussian_filter1d(shift,.84).clip(-6.1,4.8)*amount
    y=y*m.amp(np.interp(np.arange(len(y)),np.arange(len(shift))*m.STEP,shift).astype('f'))
    return y

def shade(db,source,strength=.87):
    if not source.colour:return db
    p=m.amp(db)**2
    target,span,attack,scale=summarize(p)
    if not target:return db
    weight=strength*min(source.scale,scale)**.46
    _,col,use,rise,bright=tonal(p)
    q=np.asarray(target)
    # Blend changes in overall brightness with per-band changes.
    # Constrain the bass so that moving to a different voicing does
    # not force the previous melody into this one.
    delta=np.asarray(source.colour)-q
    gain=np.interp(bright,span,np.asarray(source.span)-span).clip(-10.,9.)
    local=np.column_stack([np.interp(col[:,j],q[:,j],delta[:,j]) for j in range(len(F))])
    local=ndimage.gaussian_filter1d(local,.83,axis=1)
    tilt=np.clip((F-319.)/831.,0.,1.)
    local+=.39*tilt*(gain[:,None]-local)
    shape=(np.asarray(source.attack)-np.asarray(attack)).clip(-5.,5.)
    local+=.37*(np.tanh(np.maximum(.0,rise[:,None])/4.)*shape[0]+
                    np.tanh(np.maximum(.0,-rise[:,None])/3.)*shape[1])
    local=ndimage.gaussian_filter1d(local,1.94,axis=0).clip(-LEV,LEV)*weight
    u=np.interp(m.FREQ,F,np.arange(len(F)))
    j=u.astype('i').clip(0,len(F)-2)
    alpha=(u-j).astype('f')
    return db+(local[:,j]*(1.-alpha)+alpha*local[:,j+1]).astype('f')
