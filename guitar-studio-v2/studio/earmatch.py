"""Estimate a guitar's recurring sound relative to our own strings on the SAME score.

All observations are made on accepted human phrases, outside the input/output
callback. Persist only coarse per-phase level ratios, never complex spectra.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from functools import lru_cache
from types import SimpleNamespace
import hashlib
import numpy as np
from scipy import fft,ndimage,signal
from .features import change_rate,mono
from .imprint import min_phase

RATE=24000
FREQ=np.geomspace(87.,10300.,36)
N=1200
HOP=240
WINDOW=np.hanning(N).astype('f')
LIMIT=4.8


@lru_cache(1)
def banks():
    hz=np.maximum(45.,fft.rfftfreq(N,1/RATE))
    width=np.interp(FREQ,[90.,360.,7400.],[.29,.154,.18])
    a=np.exp(-.5*(np.log2(hz[:,None]/FREQ)/width)**2)
    return (a/np.maximum(.001,a.sum(axis=1,keepdims=True))).astype('f')


def bandpower(y):
    x=np.lib.stride_tricks.sliding_window_view(y,N)[::HOP]
    z=np.square(abs(fft.rfft(x*WINDOW,axis=1)))@banks()
    level=z.sum(1).clip(min=1.e-14)
    rel=10*np.log10(level/np.percentile(level,91))
    tone=10*np.log10((z/level[:,None]).clip(min=1.e-8))
    return rel,tone


def envelope(y,sr,onsets):
    """Condense a phrase into attack and body responses, relative to its played level."""
    if not len(onsets) or len(y)<.075*sr:return None
    y=change_rate(mono(y),sr,RATE)
    if np.max(abs(y),initial=0.)<1.e-7:return None
    rel,tone=bandpower(y)
    on=np.asarray(onsets)
    t=(np.arange(len(rel))*HOP+N//2)/RATE
    ix=np.searchsorted(on,t,'right')-1
    age=t-on[ix]
    live=(ix>=0)&(rel>-24)&(age<.46)
    if not live.any():return None
    values=[]
    for zone in (age<=.074,age>.074):
        keep=live&zone
        if not keep.any():keep=live
        ids=ix[keep]
        n=np.bincount(ids,minlength=len(on))
        weights=1./np.sqrt(n[ids])
        spectrum=np.average(tone[keep],axis=0,weights=weights)
        values.append(spectrum)
    return np.round(values,3).tolist()


def compare(reference,ours,notes):
    n=min(len(reference),len(ours))
    if n<.50*RATE or not notes:return None
    ra,rt=bandpower(reference[:n])
    sa,st=bandpower(ours[:n])
    t=(np.arange(len(ra))*HOP+N//2)/RATE
    on=np.asarray([g.t for g in notes])
    ix=np.searchsorted(on,t,'right')-1
    age=t-on[ix]
    duration=np.asarray([max(g.duration,*g.string_hold,.080) for g in notes])
    # Do not mistake pauses, trailing room noise or a missed attack for the instrument.
    sounding=(ix>=0)&(ra>-22)&(sa>-22)&(age<=np.minimum(.40,duration[ix]+.025))
    good=np.minimum(np.clip((rt+61)/21.,.05,1.),np.clip((st+61)/21.,.05,1.))
    gap=np.clip(rt-st,-14.,14.)
    values=[]
    counts=[]
    for zone in (age<=.074,age>.074):
        keep=sounding&zone
        if not keep.any():
            values.append(np.zeros(len(FREQ)))
            counts.append(0)
            continue
        ids=ix[keep]
        total=np.bincount(ids,minlength=len(on))
        w=good[keep]/np.sqrt(total[ids,None])
        s=w.sum(0)
        curve=(w*gap[keep]).sum(0)/s
        curve=ndimage.gaussian_filter1d(curve,.86,mode='nearest')
        values.append(curve)
        counts.append(int(np.count_nonzero(total)))
    if min(counts)<2:return None
    return dict(db=np.round(values,3).tolist(),count=counts)


def clip(x,sr,events):
    # Use a dense, short span; long imported songs never become one huge render job.
    x=mono(x)
    if len(x)<=round(LIMIT*sr):
        return change_rate(x,sr,RATE),list(events)
    now=np.asarray([g.t for g in events])
    lengths=np.searchsorted(now,now+LIMIT-.22)-np.arange(len(now))
    start=max(0,min(len(x)/sr-LIMIT,now[int(lengths.argmax())]-.033))
    a=round(start*sr)
    y=change_rate(x[a:a+round(sr*LIMIT)],sr,RATE)
    return y,[replace(g,t=g.t-a/sr,duration=min(g.duration,LIMIT-g.t+a/sr),
                      string_hold=tuple(min(h,LIMIT-g.t+a/sr) for h in g.string_hold))
              for g in events if a/sr<=g.t<a/sr+LIMIT-.04]


def prepare(x,s,events):
    if not events:return None
    human,notes=clip(x,s,events)
    if len(notes)<3:return None
    notes=[replace(g,articulation=g.articulation.removesuffix('-like')) for g in notes]
    return human,notes


def render_same(notes,p):
    from . import player,acoustics
    score=player.Score(notes,SimpleNamespace(turn=0,support=False),'answer',928,{})
    return acoustics.render(score,p,RATE,connected=True)[0]


def audition(result):
    """One deliberately identical score. Do not recompose, save or learn these controls."""
    if not result.measured_profile or not result.profile.learned:
        raise ValueError('这句没有使用历史音色。')
    pair=prepare(result.audio,result.rate,result.events)
    if not pair:raise ValueError('这句太短，无法比较。可以试试连弹三个以上的音。')
    source,notes=pair
    voices=[source,render_same(notes,result.measured_profile),render_same(notes,result.profile)]
    n=max(map(len,voices))+round(.32*RATE)
    out=np.zeros((3,n),'f')
    for z,y in zip(out,voices):
        z[:len(y)]=y
        z[:96]*=np.linspace(0.,1.,96)
        z[len(y)-720:len(y)]*=np.linspace(1.,0.,720)
        z/=max(.00001,float(np.linalg.norm(z)))
    out*=.82/max(.001,float(abs(out).max()))
    return out.ravel(),RATE


def rhythm_strings(notes,p,length):
    from .backing import pluck
    out=np.zeros(length,'f')
    layer=p.pickup if p.family=='electric' else 1
    for j,g in enumerate(notes):
        t=round(g.t*RATE)
        end=notes[j+1].t-g.t if j+1<len(notes) else .52
        n=min(length-t,round(RATE*max(.06,min(end+.032,g.duration+.025,.68))))
        if n<=0:continue
        for k,(string,pitch) in enumerate(g.strings):
            offset=round(g.spread*RATE*k/max(1,len(g.strings)-1))
            raw=pluck(p.family,string,int(pitch),layer,RATE)
            m=min(n-offset,len(raw))
            if m<=0:continue
            y=raw[:m].copy()
            tail=min(m,760)
            y[-tail:]*=np.linspace(1.,0.,tail)
            out[t+offset:t+offset+m]+=y*g.gain/(len(g.strings)**.5)
    return out


def measure(x,s,events,p):
    v=prepare(x,s,events)
    if not v:return None
    human,notes=v
    mine=render_same(notes,p)
    full=compare(human,mine,notes)
    if not full:return None
    stage=compare(human,rhythm_strings(notes,p,len(human)),notes)
    return dict(version=1,answer=full,backing=stage,voice=envelope(human,RATE,[g.t for g in notes]),
                frets=string_evidence(human,notes),
                token=hashlib.sha256(np.clip(human*32767,-32768,32767).astype('<i2').tobytes()).hexdigest()[:24])


def string_evidence(human,notes):
    from . import partials
    identity=partials.read(human,RATE,notes)
    return list(zip(identity.strings,identity.pitch,identity.velocity,identity.known,identity.magnitudes))


def fret_map(tones):
    seen=set()
    table={}
    for t in tones:
        m=t.get('mirror') or {}
        key=m.get('token')
        if not key or key in seen:continue
        seen.add(key)
        for s,p,g,known,curve in m.get('frets',()):
            table.setdefault((s,p),[]).append((g,known,curve))
    return table


def enrich(identity,tones):
    """Retain this take's touch, and fill in string positions the player did not play today."""
    from .partials import Identity
    table=fret_map(tones)
    rows=[]
    for s,p,g,k,c in zip(identity.strings,identity.pitch,identity.velocity,identity.known,identity.magnitudes):
        history=table.pop((s,p),())
        if len(history)>=2:
            center=np.median([v for _,_,v in history],axis=0)
            c=np.asarray(c)+.43*np.clip(center-c,-10.,10.)
        rows.append((s,p,g,k,tuple(map(tuple,c))))
    extras=sorted(table.items(),key=lambda kv:-len(kv[1]))
    for (s,p),votes in extras[:max(0,40-len(rows))]:
        gains,known,curves=zip(*votes)
        rows.append((s,p,float(np.median(gains)),tuple(np.mean(known,axis=0)),tuple(map(tuple,np.median(curves,axis=0)))))
    if not rows:return identity
    strings,pitches,gains,known,mags=zip(*rows)
    return Identity(pitches,strings,mags,gains,known)


@dataclass(frozen=True)
class Fit:
    rounds:int=0
    touches:int=0
    agreement:float=0.
    voice:tuple=()
    response:tuple=()
    mode:str='answer'
    context:tuple=()
    register:float=56.
    chords:float=0.
    contrast:tuple=()

    def public(self):
        return dict(rounds=self.rounds,touches=self.touches,agreement=round(self.agreement,3))

    @property
    def ready(self):
        return self.rounds>=2 and bool(self.voice) and params() is not None


def observations(tones,mode):
    seen=set()
    for item in tones:
        value=item.get('mirror')
        if not value or value.get('version')!=1 or not value.get(mode) or not value.get('token') or value['token'] in seen:continue
        seen.add(value['token'])
        data=value[mode]
        x=np.asarray(data['db'],float)
        counts=np.array(data['count'],float)
        if x.shape!=(2,len(FREQ)) or counts.shape!=(2,) or not np.isfinite(x).all():continue
        v=np.asarray(value.get('voice'),float)
        if v.shape!=x.shape or not np.isfinite(v).all() or not np.isfinite(counts).all():continue
        yield x,counts,(float(item.get('register',56.)),float(item.get('chords',0.)),tuple(map(tuple,v)))


def fit(tones,mode='answer'):
    rows=list(observations(tones,mode))
    if not rows:return Fit()
    n=len(rows)
    d=np.stack([x for x,c,_ in rows])
    counts=np.stack([c for x,c,_ in rows])
    weights=np.sqrt(counts.clip(1.,14.))[:,:,None]
    # Each gesture votes once. An outlier may move the estimate by at most 4 dB.
    center=np.median(d,axis=0)
    safe=center+np.clip(d-center,-4.,4.)
    mean=(weights*safe).sum(0)/weights.sum(0)
    diff=(safe-mean)**2
    scatter=np.sqrt(np.mean(diff,axis=0))
    direction=abs(mean)/(abs(mean)+scatter/np.sqrt(n)+.35)
    mean-=np.mean(mean[:,4:19],axis=1,keepdims=True)
    context=tuple(c for _,_,c in rows)
    values=np.stack([v for _,_,v in context])
    mid=np.median(values,axis=0)
    desired=mid+np.mean(np.clip(values-mid,-5.,5.),axis=0)
    target=tuple(tuple(map(float,r)) for r in desired)
    raw=tuple(tuple(map(float,row)) for row in mean)
    return Fit(n,int(counts.max(1).sum()),float(direction.mean()),target,raw,mode,context)


def condition(match,register,chords):
    if not match.context:return match
    keys=np.array([(p,c) for p,c,_ in match.context])
    d=(keys-[register,chords])/[6.,.39]
    w=np.exp(-.5*np.sum(d*d,1))+.045
    v=np.asarray([v for _,_,v in match.context])
    local=np.average(v,axis=0,weights=w)
    gap=(register, chords)-np.average(keys,axis=0,weights=w)
    return replace(match,register=float(register),chords=float(chords),
                   contrast=(tuple(gap),tuple(map(tuple,local))))


def predictors(match,a):
    # Predict the audible error from local colour, harmonic density, register and
    # the same player's observed residual. Share weights across all pitches.
    voice=np.asarray(match.voice)
    response=np.asarray(match.response)
    (dp,dc),local_voice=match.contrast if match.contrast else ((0.,0.),voice)
    axis=np.log2(FREQ/960.)
    wide=lambda x:ndimage.gaussian_filter1d(x,2.7,axis=-1,mode='nearest')
    fields=[]
    for k in range(2):
        one=np.ones(len(axis))
        x=voice[k]
        s=a[k]
        err=response[k]
        y=wide(s)
        target=wide(x)
        d=target-y
        prev=wide(err)
        near=wide(np.asarray(local_voice[k]))
        local=[axis,axis**2,axis**3,one*k,s,y,x,target,s-y,x-target,
               err,prev,voice[0]-voice[1],a[0]-a[1],response[0]-response[1],near,near-y]
        for v in [y,target,prev]:
            for section in [slice(0,10),slice(10,19),slice(19,28),slice(28,None)]:
                scalar=float(np.mean(v[section]))
                local.extend([scalar*one,axis*scalar])
        for freq in [155.,350.,670.,1350.,2750.,5550.,9000.]:
            window=np.exp(-.5*(np.log2(FREQ/freq)/.69)**2)
            local.extend([window,window*d,window*prev,window*(s-y),window*(x-target),window*y,window*k])
            local.extend([window*dp,window*dc,window*match.register,window*match.chords,
                          window*near,window*(near-y)])
        fields.append(np.column_stack(local))
    return np.array(fields)


@lru_cache(1)
def params():
    from .instrument import ROOT
    path=ROOT/'models'/'personal_response_1.npz'
    update=ROOT/'studio'/path.name
    if update.is_file():path=update
    if not path.exists():return None
    try:
        with np.load(path,allow_pickle=False) as f:
            w=dict(f)
            if (all(w[k].shape==(2,132) for k in ('mean','sd','coef')) and
                w['bias'].shape==(2,) and (w['sd']>0).all() and
                all(np.isfinite(v).all() for v in w.values())):return w
    except (OSError,KeyError,ValueError):pass
    return None


def predict(match,a,weights):
    f=predictors(match,a)
    k=0 if match.mode=='answer' else 1
    x=np.clip((f-weights['mean'][k])/weights['sd'][k],-4.,4.)
    db=x@weights['coef'][k]+weights['bias'][k]
    db=ndimage.gaussian_filter1d(db,.88,axis=-1,mode='nearest')
    # Only allow high-frequency boost where strings already have harmonics.
    db=db.mean(0)+np.clip(.84*(db-db.mean(0)),-2.,2.)
    n=match.rounds
    if not n:return np.zeros_like(db)
    response=np.asarray(match.response)
    # Uncertain positive residuals often mean missing harmonics, not low gain.
    # Do not amplify string noise when the player moves into another register.
    ceiling=np.interp(FREQ,[90.,390.,4200.,8100.],[.5,3.,3.,1.])*np.clip((a+68)/17.,0.,1.)
    if not k:
        ceiling*=np.clip((response+.15)/3.,.04,1.)
        db-=np.maximum(0.,np.mean(db[:,5:15],axis=1,keepdims=True))
    confidence=(n-1)/(n+2.)
    db=np.clip(db,-8.,ceiling)
    return db*np.interp(FREQ,[100,350,800,1500],[.1,.52,.84,1.])*confidence


def residual(y,sr,onsets,match):
    if not match.ready:return None
    sound=envelope(y,sr,onsets)
    if sound is None:return None
    a=np.asarray(sound)
    w=params()
    return tuple(tuple(map(float,r)) for r in predict(match,a,w))


@lru_cache(48)
def impulse(row,sr):
    return min_phase(np.r_[0.,FREQ,sr*.5],np.r_[row[0],row,row[-1]],sr,n=2048,support=640)


def apply(y,sr,onsets,match,log=None):
    if not match or not match.ready or not len(y) or not len(onsets) or sr<=2*FREQ[-1]:return y
    gains=residual(y,sr,onsets,match)
    if not gains:return y
    if log is not None:
        log['personal_tone']=dict(**match.public(),peak_db=round(float(np.max(np.abs(gains))),2))
    def eq(row):
        kernel=impulse(row,sr)
        if y.ndim==2:kernel=kernel[:,None]
        return signal.oaconvolve(y,kernel,axes=0)[:len(y)]
    # Continuous filter states across note boundaries, with smoothed changes in pick emphasis.
    on=np.asarray(onsets)
    t=np.arange(0.,len(y)/sr+.012,.004)
    age=t-on[np.maximum(np.searchsorted(on,t+.012,side='right')-1,0)]
    p=ndimage.gaussian_filter1d(np.clip((.118-age)/.086,0.,1.),2.)
    phase=np.interp(np.arange(len(y))/sr,t,p).astype('f')
    if y.ndim==2:phase=phase[:,None]
    a,b=map(eq,gains)
    z=b+(a-b)*phase
    # Suppress gain preference in comparisons and avoid jumps during live calibration.
    scale=np.sqrt((np.sum(y*y,dtype='d')+1.e-10)/(np.sum(z*z,dtype='d')+1.e-10))
    return z*float(np.clip(scale,.52,1.94))
