"""Estimate the input's tone without retaining an audio clip in dialogue memory."""
from __future__ import annotations
from dataclasses import dataclass,replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import fft,signal,ndimage
from scipy.special import softmax,expit
from .features import mono,change_rate
from .instrument import FAMILIES,ROOT
from . import contrast,patina,toneprint
from .imprint import Fingerprint,imprint
from .palette import AMPS,match
from .shaping import capture,Envelope
from .timbre import classify
from . import overdrive,pedals,surface,partials,dynamics,ghost,mixture,pressure,residue,lift,perspective
from . import finish,voiced,ambience,bridge,nail,shade,decay

RATE=24000
EDGES=np.geomspace(58.,11200.,31)
CENTERS=(EDGES[:-1]*EDGES[1:])**.5
WINDOW=1152
HOP=384
SAMPLES=24000
WAVE=np.hanning(WINDOW).astype('f')
FIRST=np.round(EDGES*2048/RATE).astype('i')
FIRST=np.maximum.accumulate(FIRST-np.arange(len(FIRST)))+np.arange(len(FIRST))
TYPES=FAMILIES+('drive',)
TONE_NAMES=('auto','steel','nylon','electric','crunch','drive','delay','reverb','chorus')
TIMBRE_MODEL='sound_4'

def spectra(x):
    if len(x)<WINDOW:x=np.pad(x,(0,WINDOW-len(x)))
    frames=np.lib.stride_tricks.sliding_window_view(x,WINDOW)[::HOP]
    z=np.abs(fft.rfft(frames*WAVE,2048,axis=1))
    power=np.add.reduceat(z*z,FIRST,axis=1)[:,:-1]
    return power,z

def descriptors(x):
    power,z=spectra(x)
    energy=power.sum(1)
    best=float(energy.max())
    active=energy>=max(1.e-11,best*.008)
    if not np.any(active):active[:]=True
    energy=energy[active]
    z=z[active,5:956]
    scale=np.maximum(1.e-9,energy[:,None])
    db=10*np.log10(np.maximum(power[active]/scale,1.e-8))
    bins=np.array([0,13,22,26,30])
    broad=10*np.log10(np.maximum(np.add.reduceat(power[active],bins[:-1],axis=1)/scale,1.e-8))
    slope=np.diff(db,n=2,axis=1)
    groups=z[:,:944].reshape(len(z),59,16)
    contrast=np.log((groups.max(2)+1.e-8)/(groups.mean(2)+1.e-8))
    noise=np.mean(contrast.reshape(len(z),59)[:,:54].reshape(len(z),9,6),axis=2)
    dynamics=np.max(abs(x))/max(1.e-7,np.sqrt(np.mean(x*x)))
    extra=np.r_[np.mean(broad,0),np.std(broad,0),np.mean(noise,0),np.std(noise,0),
                np.std(slope),np.log(max(dynamics,.001)),np.mean(z.max(1)**2/scale[:,0])]
    return np.r_[db.mean(0),db.std(0),np.mean(abs(slope),0),extra].astype('f')

def averaged(x,rate):
    y=change_rate(mono(x),rate,RATE)
    p,_=spectra(y[:RATE*18])
    valid=p.sum(1)>max(1.e-10,p.sum(1).max()*.012)
    if not valid.any():return np.full(30,-26.)
    a=p[valid]
    level=np.sqrt(a/(1.e-8+a.sum(1,keepdims=True)))
    envelope=20*np.log10(np.maximum(level.mean(0),1.e-5))
    return ndimage.gaussian_filter1d(envelope,.81)

def level(y,sr):
    x=mono(y)
    hop=max(1,sr//50)
    if len(x)<hop:return float(np.sqrt(np.mean(x*x)+1.e-12))
    power=(x[:len(x)//hop*hop].reshape(-1,hop)**2).mean(1)
    use=power>max(power.max()*.011,1.e-10)
    return float(np.sqrt(power[use].mean())) if use.any() else 0.

def tuning(y,rate,events):
    # Independent first/second partial estimates. Wide excursions and fifth
    # partials are excluded from estimating the open-string reference.
    offsets=[]
    for g in events[-14:]:
        if g.duration<.164 or g.articulation in ('slide-like','bend-like'):continue
        seg=y[round((g.t+.043)*rate):round((g.t+min(g.duration,.34))*rate)]
        if len(seg)<rate*.096:continue
        n=32768
        power=abs(fft.rfft(seg*np.hanning(len(seg)),n))
        peaks=signal.find_peaks(power,height=.085*power.max())[0]
        for note in g.notes:
            f=440*2**((note-69)/12)
            for partial in (1,2):
                if not len(peaks):continue
                i=int(peaks[np.argmin(abs(peaks-f*n/rate*partial))])
                v=power[i-1:i+2]
                location=i+.5*(v[2]-v[0])/max(1.e-8,2*v[1]-v[0]-v[2])
                cents=1200*np.log2(location*rate/(n*f*partial))
                if abs(cents)<44:offsets.append(float(cents))
    if len(offsets)<3:return 0.
    return float(np.clip(np.median(offsets),-31.,31.))

@lru_cache(2)
def weights(name='instrument'):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}
def classes(x,w):
    h=(x-w['mean'])/w['std']
    for k in range(3):
        h=h@w['w'+str(k)]+w['b'+str(k)]
        if k!=2:h*=expit(h)
    return h

def windows(y):
    if len(y)<SAMPLES:return [y]
    lo=max(0,len(y)-RATE*16)
    return [y[i:i+SAMPLES] for i in np.linspace(lo,len(y)-SAMPLES,min(11,1+len(y)//SAMPLES),dtype=int)]

def detect_delay(y):
    # Repeated short echoes in the attack envelope require sample-level
    # correlation as well. Do not label a repeated musical pattern as a pedal.
    if len(y)<.49*RATE:return 0.,0.
    a=y[-RATE*4:]
    # Locally whiten the spectrum. Raw and differentiated autocorrelation
    # retain string periodicity, particularly on a sustained, low open E.
    if not len(a) or np.std(a)<1.e-7:return 0.,0.
    n=len(a)
    size=fft.next_fast_len(n*2)
    power=abs(fft.rfft(a,size))**2
    smooth=ndimage.uniform_filter1d(power,121)
    detail=power/np.maximum(smooth,power.max()*1.e-7)
    freq=fft.rfftfreq(size,1./RATE)
    # Hum harmonics recur at mains-related lags, especially with high gain.
    for mains in (50,60):
        delta=np.abs((freq+mains/2)%mains-mains/2)
        detail*=np.minimum(delta/4.,1.)**2
    corr=fft.irfft(np.minimum(detail,13.),size)[:min(n//2,int(.78*RATE))]
    if len(corr)<.1*RATE:return 0.,0.
    corr/=max(1.e-9,corr[0])
    start=int(.091*RATE)
    j=int(np.argmax(corr[start:]))+start
    before=corr[max(0,j-230):j-5]
    rival=max(corr[500:j-48].max(initial=0.),corr[j+48:].max(initial=0.))
    if corr[j]<max(.155,2.65*rival,9.*np.median(abs(before))):return 0.,0.
    return j/RATE,float(np.clip(corr[j],.08,.38))

@dataclass(frozen=True)
class Profile:
    family:str
    level:float
    curve:tuple
    cents:float
    drive:float
    room:float
    delay:float
    echo:float
    brightness:float
    pickup:int
    probabilities:tuple
    selection:str='auto'
    imprint:Fingerprint=Fingerprint()
    amp:int=0
    correction:tuple=()
    fit:tuple=()
    envelope:Envelope=Envelope()
    chorus:float=0.
    spectral_fit:tuple=()
    pedal:int=-1
    circuit_scores:tuple=()
    surface:surface.Color=surface.Color()
    identity:partials.Identity=partials.Identity()
    damping:dynamics.Damping=dynamics.Damping()
    muting:ghost.Muting=ghost.Muting()
    pressure:pressure.Accent=pressure.Accent()
    detail:residue.Surface=residue.Surface()
    after:lift.After=lift.After()
    space:perspective.Space=perspective.Space()
    octaves:tuple=()
    voice:voiced.Stamp=voiced.Stamp()
    ambience:ambience.Capture=ambience.Capture()
    board:bridge.Body=bridge.Body()
    fingernail:nail.Touch=nail.Touch()
    shading:shade.Dynamics=shade.Dynamics()
    ringdown:decay.Arc=decay.Arc()
    wood:tuple=()
    intensity:contrast.Span=contrast.Span()
    radiation:patina.Print=patina.Print()
    reference_tone:toneprint.Signature=toneprint.Signature()
    inter_partial:tuple=()
    learned:object=None
    def describe(self):
        return dict(family=self.family,selection=self.selection,tuning_cents=round(self.cents,1),
                    drive=round(self.drive,3),room=round(self.room,3),echo=round(self.echo,3),
                    chorus=round(self.chorus,3),
                    delay_ms=round(self.delay*1000,1),pickup=int(self.pickup),
                    playing=self.imprint.desc(),plucking=self.surface.describe(),release=self.damping.describe(),
                    heard_gestures=self.voice.count,bridge=self.board.public(),
                    tone_positions=len(self.identity),chord_estimates=sum(float(t[1])<.93 for t in self.identity.known),
                    percussive=self.muting.describe(),pressure=self.pressure.describe(),detail=self.detail.describe(),
                    unfretting=self.after.describe(),capture=self.space.public(),
                    gain_circuit=pedals.NAMES[self.pedal] if self.pedal>=0 else None,
                    circuit_scores=[round(float(v),3) for v in self.circuit_scores],
                    amp=AMPS[self.amp],distance_db=[round(float(v),2) for v in self.fit],
                    scores={k:round(float(v),3) for k,v in zip(TYPES,self.probabilities)})

def infer_profile(audio,sr,events,previous=None,selection='auto',touches=None,*,family_hint='auto',calibrating=False):
    if selection not in TONE_NAMES:raise ValueError('未知的音色设置。')
    if family_hint not in ('auto',*FAMILIES):raise ValueError('未知的吉他类型。')
    y=change_rate(mono(audio),sr,RATE)
    floor=.043*float(np.percentile(abs(y),97))
    clips=[c for c in windows(y) if np.std(c)>floor]
    estimate=classify(clips or [y],TIMBRE_MODEL)
    pickup=int(np.argmax(estimate['pickup']))
    gain=estimate['gain']
    space=estimate['space']
    clean,low,crunch,high=gain
    drive=float(np.clip(.18*low+.73*crunch+high,0.,1.))
    prob=np.r_[estimate['family'][:2],estimate['family'][2]*np.array([1.-drive,drive])]
    timbre=averaged(y,RATE)
    measured=match(y,events,spectra,RATE)
    fit=tuple(measured.distance()) if measured else ()
    if fit:
        score=np.asarray(fit)
        # Agreement between pitch-matched spectra and the independent
        # classifier. A nonlinear pedal can invalidate this comparison.
        evidence=np.clip(score-score.mean(),-2.8,2.8)
        reliability=min(.64,.31+.074*measured.count)*(1.-prob[3])
        prob=softmax(np.log(np.maximum(prob,.00001))-reliability*np.r_[evidence,evidence[2]*.25])
    retain=False
    if previous is not None and selection=='auto' and previous.selection=='auto':
        old=np.asarray(previous.probabilities)
        a=.63 if len(events)<4 else .43
        old_family=np.r_[old[:2],old[2:].sum()]
        new_family=np.r_[prob[:2],prob[2:].sum()]
        retain=bool(old_family.argmax()==new_family.argmax() or new_family.max()<.78)
        if retain:
            if old_family.argmax()!=new_family.argmax():a=max(a,.58)
            prob=old*a+prob*(1.-a)
            timbre=.88*timbre+.12*np.asarray(previous.curve)
            pickup=previous.pickup
    family=FAMILIES[int(np.argmax(np.r_[prob[:2],prob[2:].sum()]))]
    if family_hint!='auto':
        family=family_hint
    strength=float(np.clip((drive-.115)*1.063,0.,.91))
    delay,echo=detect_delay(y)
    room=float(.031+.24*np.clip((space[3]-.28)*1.36,0.,1.))
    chorus=float(.235*np.clip((space[1]-.37)*1.53,0.,1.))
    if selection!='auto':
        family=selection if selection in FAMILIES else 'electric'
        strength={'crunch':.33,'drive':.86}.get(selection,0.)
        delay,echo=(.347,.23) if selection=='delay' else (0.,0.)
        room=.21 if selection=='reverb' else .031
        chorus=.235 if selection=='chorus' else .0
    elif family!='electric':strength=0.
    bright=float(np.clip((np.mean(timbre[21:26])+51.)/33,.03,1.))
    amp=0;correction=()
    if measured:
        pickup,amp,correction=measured.choose(family,pickup,bright,previous if retain else None)
        if retain and previous.family==family and family=='electric':
            if abs(previous.drive-strength)<.19 and (len(events)<6 or max(prob)<.82):
                amp,pickup=previous.amp,previous.pickup
        if strength>.22:amp=0
    pedal,belief=overdrive.setting(clips or [y],strength,selection,previous if retain else None)
    mark=partials.read(y,RATE,events)
    if strength<.41 and selection in ('auto',family):
        mark=mixture.read(y,events[-19:],family,mark)
    wood=()
    if family=='steel':
        from .stringsound import measured_style
        wood=measured_style(y,RATE)
    from . import colour_motion
    return Profile(family,level(y,RATE),tuple(map(float,timbre)),tuning(y,RATE,events),strength,room,
                   delay,echo,bright,pickup,tuple(map(float,prob)),selection,imprint(y,RATE,events),
                   amp,correction,tuple(map(float,fit)),capture(y,RATE,events),chorus,
                   tuple(map(float,np.r_[gain,space])),pedal,belief,
                   surface.measure(y,RATE,events) if family=='steel' else surface.Color(),
                   mark,dynamics.measure(y,RATE,events),
                   ghost.describe(ghost.estimate(y,RATE,events) if touches is None else touches,events),
                   pressure.measure(y,RATE,events),residue.inspect(y,RATE,events),lift.inspect(y,RATE,events),
                   perspective.hear(y,RATE,family,events,previous.space if retain else None)
                   if selection in ('auto',family) else perspective.Space(),finish.observe(y,RATE),
                   voiced.inspect(y,RATE,events) if selection in ('auto',family) else voiced.Stamp(),
                   ambience.capture(y,RATE) if selection in ('auto',family) else ambience.Capture(),
                   bridge.hear(y,RATE,events,previous.board if retain else None) if family=='nylon' else bridge.Body(),
                   nail.capture(y,RATE,events) if family=='nylon' and selection in ('auto',family) else nail.Touch(),
                   shade.hear(y,RATE,events,level(y,RATE)),
                   decay.capture(y,RATE,events) if family=='steel' and selection in ('auto',family) else decay.Arc(),wood,
                   contrast.capture(y,RATE) if wood else contrast.Span(),
                   patina.capture(y,RATE) if wood and selection in ('auto',family) else patina.Print(),
                   toneprint.observe(y,RATE,events) if calibrating else toneprint.Signature(),
                   colour_motion.capture(y,events) if selection in ('auto',family) and strength<.54 else ())
