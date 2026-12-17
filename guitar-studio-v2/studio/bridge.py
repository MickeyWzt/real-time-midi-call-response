"""Excite a measured classical guitar bridge at contact and release.

The note's speaking string is generated in acoustics. These modes are
driven by the right hand and the release of a held fret. A shared resonator
outlives an individual stroke. No part of the player's waveform is copied.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import signal,fft,ndimage
from .instrument import SR,ROOT
from .features import mono,change_rate
from .strings import TUNING

RATE=24000
FULL=12288
FREQ=np.geomspace(74.,2100.,67).astype('f')

@lru_cache(1)
def weights():
    with np.load(ROOT/'models'/'nylon_body.npz',allow_pickle=False) as f:return dict(f)

def impulse(head,modes,length):
    t=np.arange(length,dtype='f')[:,None]/SR
    q=modes[modes[:,1]>0.]
    freq,damp,a,b=q.T
    phase=2.*np.pi*t*freq
    body=np.exp(-damp*t)*(a*np.sin(phase)+b*np.cos(phase))
    y=body.sum(axis=1)
    y[:len(head)]+=head
    fade=min(length//4,1676)
    y[-fade:]*=np.cos(np.linspace(0.,np.pi*.5,fade,dtype='f'))**2
    return y.astype('f')

def whiten(z):
    y=20.*np.log10(np.maximum(z,1.e-9))
    x=y-ndimage.gaussian_filter1d(y,3.9,axis=-1,mode='nearest')
    return np.clip(x,-12.,12.)/np.linalg.norm(x,axis=-1,keepdims=True).clip(.001)

def summary(z):
    hz=fft.rfftfreq(z.shape[-1],1/SR)
    a=np.abs(fft.rfft(z,axis=-1))
    curve=np.exp(-.5*((hz[:,None]-FREQ)/(18.+.027*FREQ))**2).astype('f')
    curve/=curve.sum(0)
    return whiten(np.sqrt((a**2)@curve))

def catalogue(w):
    rows=[]
    for h,shape in zip(w['head'],w['modes']):
        y=np.stack([impulse(a,b,5760) for a,b in zip(h,shape)])
        rows.append(summary(y))
    return np.stack(rows)

@lru_cache(1)
def palette():
    data=weights()
    if 'curve' in data:return data['curve']
    return catalogue(data)

@lru_cache(32)
def bodies(index):
    w=weights()
    body=np.stack([impulse(h,s,FULL) for h,s in zip(w['head'][index],w['modes'][index])])
    return body/np.maximum(.001,np.linalg.norm(body,axis=1).mean())

@dataclass(frozen=True)
class Body:
    index:int=-1
    observations:int=0
    stability:float=0.
    contact:float=0.
    def public(self):
        return dict(measurement=int(weights()['id'][self.index]) if self.index>=0 else None,
               strokes=self.observations,distinction=round(self.stability,4),force_mix=round(self.contact,4))

@lru_cache(1)
def stage():
    hz=fft.rfftfreq(4096,1./RATE)
    bins=np.flatnonzero(hz<=2500.)
    projection=np.exp(-.5*((hz[bins,None]-FREQ)/(22.+.030*FREQ))**2).astype('f')
    projection/=projection.sum(0)
    return hz[bins],projection

def hear(x,sr,events,previous=None):
    """Estimate body colour from energy not explained by fretted pitches.
    Similarity is only a shape clue, never an instrument identification.
    """
    if not events:return Body()
    y=change_rate(mono(x),sr,RATE)
    hz,projection=stage()
    samples=[]
    level=[]
    low=[];registers=[]
    for g in events[-36:]:
        if g.duration<.072 or g.articulation in ('palm-mute','dead','hammer','pull-off'):continue
        onset=round(g.t*RATE)
        start=onset-round(.005*RATE)
        useful=min(round(.083*RATE),len(y)-max(0,start))
        if useful<.046*RATE:continue
        z=y[max(0,start):max(0,start)+useful]
        win=np.hanning(useful).astype('f')**.54
        a=abs(fft.rfft(z*win,4096)[:len(hz)])
        total=np.linalg.norm(a)
        if total<.002:continue
        f=440.*2.**((np.asarray(g.notes)-69)/12)
        # A partial which changes with the melody is weak evidence of a
        # shared body resonance. Its neighbours can still be informative.
        harmonic=np.maximum(1.,np.rint(hz[:,None]/f))*f
        dist=np.min(abs(hz[:,None]-harmonic),axis=1)
        attenuation=.047+.953*(1.-np.exp(-.5*(dist/(22.+.007*hz))**2))
        power=(a*attenuation).astype('f')**2
        envelope=((power@projection)/((attenuation.astype('f')**2)@projection).clip(.002))**.5
        samples.append(whiten(envelope))
        level.append(total)
        registers.append(float(np.mean([s for s,p in g.strings]))/2.5)
        if min(f)>210.:
            low.append(np.linalg.norm(a[(hz>60)&(hz<.74*min(min(f),320.))])/total)
    if not samples:return Body()
    loud=np.array(level)
    w=np.clip(loud/np.median(loud),.1,1.7)**.5
    # At every string position compare only a smooth spectral signature.
    library=palette()
    distance=np.arange(3)[None,:]-np.array(registers)[:,None]
    reg=np.exp(-.5*(distance/.76)**2)
    reg/=reg.sum(1,keepdims=True)
    scores=np.einsum('tm,ptm->p',np.asarray(samples),np.einsum('tk,pkm->ptm',reg,library)*w[:,None])/w.sum()
    candidates=np.argsort(-scores)
    index=int(candidates[0])
    strength=float(np.clip((scores[index]-np.median(scores))/.158,.0,1.)*min(1.,len(w)/7.))
    if previous and previous.index>=0 and scores[previous.index]+.056>scores[index]:index=previous.index
    # Bass ringing from the previous chord may intrude on a new note.
    # A low percentile of the isolated high-string cases limits its vote.
    unvoiced=float(np.percentile(low,25)) if len(low)>=3 else .125
    amount=float(np.clip(.049+.59*unvoiced,.065,.28)*(.71+.29*strength))
    return Body(index,len(samples),strength,amount)

def excite(items,samples,seed):
    # A released pluck drives the bridge after a fraction of a string
    # period. Contact width changes with nail/flesh and pulling force.
    rng=np.random.default_rng([int(seed),8167])
    u=np.zeros((3,samples),'f')
    for g in items:
        if g.articulation in ('palm-mute','dead','hammer','pull-off'):continue
        for j,(s,p) in enumerate(g.strings):
            offset=g.offsets[j] if g.offsets else .0
            at=g.t+offset
            gain=g.gain*(g.dynamics[j] if g.dynamics else 1.)/len(g.notes)**.5
            f=440.*2.**((p-69)/12.)
            index=s//2
            position=np.clip(rng.normal(.20 if s<3 else .159,.021),.067,.27)
            distance=position/f
            # Finite contact instead of a point impulse. Use a rounded
            # short pressure pulse then a weaker return of opposite sign.
            landed=at+.5*distance
            nail=float(np.clip(.52*gain+.19*(s>=3)+rng.normal(.0,.064),.18,.99))
            width=.00034+.00078*(1.-nail)
            duration=g.string_hold[j] if g.string_hold else g.duration
            for arrival,strength,size in ((landed,1.,width),(landed+distance,-.48,width*1.58),
                    (g.t+duration,.072 if p==TUNING[s] else .29,width*2.1)):
                i=max(0,round(SR*arrival));n=min(samples-i,round(SR*size))
                if n<5:continue
                force=np.hanning(n).astype('f')/np.sqrt(.375*n)
                u[index,i:i+n]+=np.float32(strength*gain)*force
    return u

def render(y,items,body,seed):
    if body.index<0 or body.contact<=0 or len(y)<48:return y
    u=excite(items,len(y),seed)
    h=bodies(body.index)
    # The bridge is shared. Excitations continue underneath subsequent
    # contacts without cutting the modal response at each note boundary.
    z=signal.oaconvolve(u,h,axes=-1)[:,:len(y)].sum(0)
    wet=np.linalg.norm(z)
    if wet<.0001:return y
    mix=np.clip(np.linalg.norm(y)/wet,0.,120.)*body.contact
    return y+z*np.float32(mix)
