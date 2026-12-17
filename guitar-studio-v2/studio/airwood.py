"""Plucked and frictional force radiated by the same soundboard."""
from __future__ import annotations
import numpy as np
from scipy import signal,ndimage
from . import patina,pressure_field as field,wood,winding,ghost,radiation as m
from .features import change_rate
from .instrument import SR

NAME='radiation_2'
DEPTH=.88
SHADE=.91
HAND=1.

def enabled(plan,p):
    return bool(DEPTH and p.family=='steel' and p.selection in ('steel','auto','locked')
        and plan.search.get('left_hand') and p.radiation.style and len(plan.gestures)>1)

def shift_sound(move,style,rng):
    # Wound-string slip excites both a swept ridge and a pair of
    # longitudinal resonances. Preserve the change in friction at lift.
    rate=SR
    raw=winding.friction(move,rng)
    n=len(raw)
    if n<96:return raw
    t=np.arange(n)/n
    top=float(np.clip(rng.normal(style.pitch,159.),1530.,3260.))
    aim=float(np.clip(np.sign(move.travel)*.57+.061,-.54,.72))
    # Stick-slip locking and unlocking about the natural frequency,
    # rather than a pure whistle rising by a fixed interval.
    base=np.interp(t,[0.,.21,.41,.76,1.],[.62,.89,.985,1.,1.15])
    if aim<0.:base=base[::-1]
    degree=np.clip(np.interp(t,np.linspace(0.,1.,11),rng.normal(1.,.041,11)),.83,1.16)
    speed=base*degree
    throb=rng.standard_normal(n)
    wobble=winding.band(throb,90.,390.)
    ridge=top*speed*(1.+.013*wobble)
    angle=np.cumsum(ridge)*2.*np.pi/rate
    noise=winding.band(rng.standard_normal(n),1800.,5370.)
    peak=.42+(.07 if aim>.0 else -.03)+rng.uniform(-.09,.09)
    env=np.exp(-.5*((t-peak)/.192)**2)+rng.uniform(.21,.54)*np.exp(-.5*((t-.68)/.104)**2)
    slip=(np.sin(angle)+.51*np.sin(2.*angle+.72)+.13*np.sin(3.*angle)+.32*noise)
    width=np.sin(np.pi*t)**.83
    slip=slip*width*env
    slip/=max(.007,np.std(slip))
    y=slip*.92+raw*.17
    return (y/max(.01,np.max(abs(y)))*2.85).astype('f')

def fretboard(length,score,p,level,rng,*,bed=None):
    sound=np.zeros(length,'f')
    shifts=winding.choose(score)
    stamp=p.radiation
    if not shifts or not HAND:return sound,[]
    amplitude=float(np.clip(10.**(.05*stamp.scrape),.017,.46))
    # A slide is most likely when there is a gap and the left hand
    # travels a substantial distance along a wound string. A small
    # wrist change or a lifted hand has little contact with the wire.
    allowance=min(len(shifts),int(np.rint(stamp.rate*(length/SR)*.67)))
    if len(shifts)>1:allowance=min(len(shifts)-1,allowance)
    weights=[]
    for item in shifts:
        remaining=score.gestures[item.index].t-item.time
        space=float(np.clip(remaining/.19,.34,1.24))
        area=min(1.,item.duration/.095)*min(1.,abs(item.travel)/.054)
        weights.append(item.peak*space*area*(1.23 if item.source<=2 else .75))
    active=set()
    for j in np.argsort(weights)[::-1]:
        if len(active)>=allowance or weights[j]<.032:break
        if all(abs(shifts[q].time-shifts[j].time)>.86 for q in active):active.add(j)
    played=[]
    for j,item in enumerate(shifts):
        a=round(item.time*SR)
        size=min(round(item.duration*SR),length-a)
        if a<0 or size<94:continue
        main=weights[j]==max(weights)
        audible=bool(stamp.count and j in active)
        if audible:
            partial=shift_sound(item,stamp,rng)
            gain=amplitude*(.49 if main else .28)*rng.uniform(.8,1.03)
        else:
            partial=winding.friction(item,rng)
            gain=rng.uniform(.0021,.0091)
        gain*=min(1.,item.peak/.126)**.85*HAND
        n=min(size,len(partial))
        if bed is not None and audible:
            # A synthetic shift in a gap used to inherit the forte level
            # of the entire phrase. Measure the ringing strings *here*.
            local=float(np.sqrt(np.mean(bed[a:a+n]**2)))
            rub=float(np.sqrt(np.mean(partial[:n]**2)))
            limit=(.0022+.055*min(1.,local/max(level,1.e-6)))/max(.1,rub)
            gain=min(gain,limit)
        sound[a:a+n]+=partial[:n]*(level*gain)
        played.append(dict(**item.public(),radiated=round(gain,5),winding=audible))
    return sound,played

def play(tracks,score,p,log,rng,*,natural=False):
    stamp=p.radiation
    moves=wood.contact_matrix(score.gestures,log)
    original=tracks.sum(0)
    dry=change_rate(original,SR,m.RATE)
    seed=int(score.seed)+score.intent.turn*659
    x=field.filterbank(dry,moves,stamp.style,stamp=stamp,amount=DEPTH,depth=SHADE,
             fine=.61,fill=.77,w=m.model(NAME),seed=seed,pulse=.98,contact=.43)
    x=change_rate(x,m.RATE,SR)[:len(original)]
    if len(x)<len(original):x=np.pad(x,(0,len(original)-len(x)))
    # Retain the physical attack above the acoustic model's bandwidth.
    if np.max(abs(x))<1.e-6 or not np.isfinite(x).all():return None
    k=min(len(x)//480,2000)
    def quantile(y):
        return float(np.percentile(np.sqrt((y[:k*480].reshape(k,-1)**2).mean(1)),93))
    gain=quantile(x)
    strength=max(1.e-4,quantile(original))
    air=signal.sosfilt(signal.butter(3,11300.,'highpass',fs=SR,output='sos'),original)
    x+=air*(gain/strength*.62)
    taps=np.zeros_like(tracks)
    log[0]['soft_strokes']=ghost.play(taps,score,p,rng)
    x+=taps.sum(0)*(gain/strength*.93)
    handling,trace=fretboard(len(x),score,p,gain,rng,bed=x if natural else None)
    x+=handling
    log[0].update(radiation=dict(name=NAME,source=stamp.count,weight=DEPTH,shade=SHADE),
                  handling=trace,contacts=0)
    return x*(strength/max(.001,gain))
