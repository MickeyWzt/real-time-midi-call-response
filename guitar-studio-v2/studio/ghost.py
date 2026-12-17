"""Off-beat hand contact is part of the rhythm without being a new chord.
Estimate soft excitation in a released gap; never trigger a pitched answer
from unvoiced audio alone.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy import signal,ndimage,fft
from .instrument import bank,SR
from . import repair
from .features import change_rate

@dataclass(frozen=True)
class Tap:
    at:float
    strength:float
    tone:float
    size:float
    phase:float
    after:int
    brush:bool=False
    up:bool=False
    color:tuple=()
    def public(self):
        return dict(start=round(float(self.at),4),gain=round(float(self.strength),3),
                    pitched_fraction=round(float(self.tone),3),duration=round(float(self.size),3),
                    phase=round(float(self.phase),4),after=int(self.after),
                    action='muted-sweep' if self.brush else 'tap',
                    direction=('up' if self.up else 'down') if self.brush else None)

@dataclass(frozen=True)
class Muting:
    hits:int=0
    fraction:float=0.
    phase:float=.5
    power:float=.0
    tone:float=.0
    width:float=.11
    def describe(self):
        return dict(hits=self.hits,rate=round(self.fraction,3),phase=round(self.phase,3),
                   power=round(self.power,3),tone=round(self.tone,3),width=round(self.width,3))

def estimate(audio,sr,events):
    """Score weak contacts by sudden rise and transient energy over local room noise."""
    if not events:return []
    # File mode can contain minutes. Leave the STFT and crest calculation
    # bounded and translate the sample clock at chunk boundaries.
    if len(audio)>sr*26:
        from dataclasses import replace
        hits=[]
        for i in range(0,len(audio),20*sr):
            base=max(0,i-2*sr)
            cur=[(j,replace(g,t=g.t-base/sr)) for j,g in enumerate(events)
                 if base/sr<=g.t<(i/sr+23.)]
            if not cur:continue
            for hit in estimate(audio[base:i+23*sr],sr,[g for j,g in cur]):
                t=hit.at+base/sr
                if i<=t*sr<i+20*sr:
                    hits.append(replace(hit,at=t,after=cur[hit.after][0] if hit.after>=0 else -1))
        return hits
    rate=12000;hop=60;n=240
    x=change_rate(audio,sr,rate)
    if len(x)<n*4:return []
    x=signal.sosfilt(signal.butter(2,60.,'highpass',fs=rate,output='sos'),x).astype('f')
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,n//2),n)[::hop]
    spec=abs(fft.rfft(frames*np.hanning(n).astype('f'),axis=1))
    high=np.linalg.norm(spec[:,13:104],axis=1)
    novelty=np.linalg.norm(np.maximum(.0,spec[2:]-spec[:-2]*1.05),axis=1)
    energy=np.linalg.norm(spec[:,1:],axis=1)
    mean=np.sqrt(np.sum(frames**2,1)/n)
    slow=ndimage.uniform_filter1d(energy,4)
    novelty=np.r_[0.,0.,novelty]
    t=np.asarray([g.t for g in events]);end=t+np.asarray([g.duration for g in events])
    at=np.clip(np.rint(t*200).astype(int),0,len(mean)-1)
    power=np.array([np.max(slow[i:i+18],initial=1.e-6) for i in at])
    ref=float(np.percentile(power,63))
    if ref<.0001:return []
    delta=novelty+.71*np.r_[0.,np.maximum(0,np.diff(high))]
    pks=signal.find_peaks(delta,height=.012*ref,distance=18)[0]
    result=[]
    for k in pks:
        a=k*.005
        j=int(np.searchsorted(t,a)-1)
        next_onset=(t[j+1] if j+1<len(t) else len(x)/rate)
        before=end[j] if j>=0 else -.12
        if a-before<.045 or next_onset-a<.076 or k<6:continue
        if j>=0 and a-t[j]<.126:continue
        region=slice(max(0,k-15),k-2)
        noise=np.median(energy[region])
        hiss=np.median(high[region])
        tip=np.max(high[k-1:k+6])
        peak=np.max(slow[k-1:k+7])
        weight=peak/ref
        snap=tip/max(hiss,ref*.0003)
        rise=peak/max(noise,ref*.001)
        if weight<.028 or weight>.46 or tip<ref*.0027:continue
        # Require both end of the previous vibration and a distinct, new
        # broadband contact. Infer no rhythm from a decaying reverberation.
        if rise<1.55 or snap<1.75 or max(snap,rise)<2.7:continue
        if j<0 and weight<.047:continue
        tone=float(np.clip(np.median(energy[k+5:k+14])/max(.00001,peak),.0,.85))
        limit=min(round(next_onset*200)-5,k+43)
        above=np.flatnonzero(slow[k:limit]>peak*.28)
        width=min(.22,max(.054,((above[-1]+1)*.005 if len(above) else .063)))
        if j>=0 and j+1<len(t):
            frac=(a-t[j])/max(.055,next_onset-t[j])
        else:frac=-1.
        result.append(Tap(float(a),float(weight),tone,float(width),float(frac),j))
    return result

def describe(hits,events):
    interior=[t for t in hits if 0<t.phase<.94]
    if not hits:return Muting()
    valid=[h for h in hits if h.after>=0] or hits
    v=float(np.median([h.phase for h in interior])) if interior else .5
    return Muting(len(hits),len(valid)/len(events),v,float(np.median([h.strength for h in valid])),
                  float(np.median([h.tone for h in valid])),float(np.median([h.size for h in valid])))

def arrange(events,muting,intent,rng):
    """Choose places in the new phrasing where a returning hand can be heard."""
    if not muting.hits or muting.power<.041 or len(events)<2:return ()
    possibilities=[]
    for j,(a,b) in enumerate(zip(events,events[1:])):
        span=b.t-a.t;free=span-max((a.duration,*a.string_hold))
        if free<.146 or span<.247:continue
        phase=np.clip(muting.phase+rng.normal(0.,.032),.32,.79)
        center=float(np.clip(span*phase,span-free+.056,span-.089))
        height=(.42+b.gain)*free/(.24+span)
        if a.multi or b.multi:height*=1.20
        if b.articulation in ('hammer','pull-off','slide'):continue
        possibilities.append((height,j,span,center))
    if not possibilities:return ()
    count=max(1,min(round(muting.fraction*len(events)),1+len(events)//4))
    result=[]
    for _,j,span,center in sorted(possibilities,reverse=True)[:count]:
        at=events[j].t+center
        size=min(muting.width,span-center-.03)
        result.append(Tap(float(at),float(min(.212,muting.power*rng.uniform(.79,1.1))),
                          muting.tone,float(size),float(center/span),j))
    return tuple(sorted(result,key=lambda h:h.at))

def play(tracks,score,profile,rng):
    """A brushed muted low string and the attack of a hand on the instrument.
    All sources are single string contacts or isolated body noises.
    """
    count=0
    for hit in score.ghosts:
        event=score.gestures[max(0,min(hit.after,len(score.gestures)-1))]
        start=round(hit.at*SR)
        length=min(tracks.shape[1]-start,round((hit.size+.044)*SR))
        if start<0 or length<160:continue
        electric=profile.family=='electric'
        if hit.brush and event.multi:
            from . import rakes
            y=rakes.play(event,hit,profile,length,rng)
            level=float(np.sqrt(np.mean(y[:round(.064*SR)]**2)))
            if level>.001:
                gain=hit.strength/(max(.012,level)*(1.+profile.drive))
                tracks[event.strings[0][0],start:start+length]+=y*float(gain)
                count+=1
                continue
        lib=bank('contact' if electric else 'soundboard')
        if electric:keys=[k for k in lib.info if k[0]==0]
        else:keys=[k for k in lib.info if k[2]==20 and k[0] in (0,3)]
        if not keys:continue
        raw=lib.read(keys[int(rng.integers(len(keys)))])
        z=np.zeros(length,'f')
        n=min(len(raw),length)
        z[:n]=raw[:n]*(1.-.74*hit.tone)
        # The low string can speak faintly even if no stable fretted chord
        # survives. Do not classify the remaining pitch as a separate chord.
        for k,(s,p) in enumerate(event.strings[:2]):
            layer=2 if electric else 6
            mute=bank('touch' if electric else 'soundboard')
            ix=(s,p,layer)
            if ix not in mute.info:continue
            x=repair.read(mute,ix)
            shift=int(.009*k*SR)
            n=min(length-shift,len(x))
            if n>0:z[shift:shift+n]+=hit.tone*x[:n]/(1.+k)
        t=np.arange(length)/SR
        z*=np.minimum(1.,t/.002)*np.exp(-t/max(.041,hit.size*.74))
        f=min(round(.034*SR),length)
        z[-f:]*=np.linspace(1.,0.,f)
        measured=float(np.sqrt(np.mean(z[:int(.045*SR)]**2)))
        amp=hit.strength*(1.12 if event.multi else .93)/(1.+profile.drive)
        tracks[event.strings[0][0],start:start+length]+=z*float(amp/max(.01,measured))
        count+=1
    return count
